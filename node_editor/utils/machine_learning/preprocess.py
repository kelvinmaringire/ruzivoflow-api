"""
Preprocess node — sklearn ColumnTransformer + Pipeline for ML-ready features.

Transforms raw schema features from Feature Selection: encoding, scaling,
constant-column removal, optional univariate statistical selection, and target encoding.
Missing values should be handled upstream (e.g. Cleaning node).

Other ML nodes own adjacent steps:
  - split_data: train/test split
  - feature_select: schema only (target, features, passthrough, ignored columns)
  - cleaning: missing values, outliers, text cleanup
  - train / evaluate / predict: modeling and metrics

Fit mode: fit on train parquet, persist preprocessor + transformed parquet.
Transform-only is handled by a separate downstream node.

formData (snake_case):
  - node_item_id
  - numeric_scaler, categorical_encoder (default for categorical columns)
  - categorical_encoders — optional per-column map, e.g. {"region": "onehot", "plan_tier": "label"}
  - encode_target, drop_constant, variance_threshold
  - selection_method (none|select_k_best|select_percentile), k, percentile, score_func, random_state

target_column, task_type, selected_features, and passthrough_columns are read from upstream
ml_config (Feature Selection).

Statistical selection runs after ColumnTransformer + VarianceThreshold on the encoded numeric
matrix during fit; the fitted selector is stored in the preprocessor artifact.

response_data (snake_case only):
  - parquet_file_id, preprocessor_file_id / preprocessor_file_url / preprocessor_file_title
  - preprocess_config (includes selection settings; feature_selection scores when selection_method != none)
  - column_mapping, stats, plotly_figure, preview_max_rows
  - ml_config — pass-through with selected_features updated to final encoded output column names

Preprocessor joblib artifact (Models collection, title ``{html_id}_preprocessor``):
  - pipeline, feature_selector, target_encoder, feature_columns, output_feature_names
  - column_mapping, config, ml_config — used for predict and target label decode
    (``target_encoder.inverse_transform``); categorical inverse decode is not fully round-tripped for one-hot.
"""
from __future__ import annotations

import io
import math
import re
from collections import defaultdict
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from django.core.files.base import ContentFile
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import (
    SelectKBest,
    SelectPercentile,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_TASK_TYPES = frozenset({"classification", "regression"})
_NUMERIC_SCALERS = frozenset({"none", "standard", "robust", "minmax"})
_CATEGORICAL_ENCODERS = frozenset({"none", "onehot", "ordinal", "label"})

_SCALER_CLASSES = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}

_SCORE_FUNCS = {
    "f_classif": f_classif,
    "f_regression": f_regression,
    "mutual_info_classif": mutual_info_classif,
    "mutual_info_regression": mutual_info_regression,
}
_CLASSIFICATION_SCORES = frozenset({"f_classif", "mutual_info_classif"})
_REGRESSION_SCORES = frozenset({"f_regression", "mutual_info_regression"})
_MUTUAL_INFO_SCORES = frozenset({"mutual_info_classif", "mutual_info_regression"})
_DEFAULT_RANDOM_STATE = 42
_SELECTION_METHODS = frozenset({"none", "select_k_best", "select_percentile"})
_SELECTION_SCOPE = "univariate"
_SELECTION_LIMITATION = (
    "Scores each encoded feature independently; does not capture interactions, "
    "multicollinearity, or joint nonlinear effects."
)


class _CategoricalLabelEncoder(BaseEstimator, TransformerMixin):
    """Apply sklearn LabelEncoder per categorical column (one integer column each)."""

    def fit(self, X, y=None):
        matrix = self._as_2d(X)
        self.encoders_: List[LabelEncoder] = []
        for col_idx in range(matrix.shape[1]):
            encoder = LabelEncoder()
            encoder.fit(matrix[:, col_idx].astype(str))
            self.encoders_.append(encoder)
        self.n_features_in_ = matrix.shape[1]
        return self

    def transform(self, X):
        matrix = self._as_2d(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("Column count mismatch for label encoder transform.")
        encoded_cols = []
        for col_idx, encoder in enumerate(self.encoders_):
            values = matrix[:, col_idx].astype(str)
            known = set(encoder.classes_)
            encoded_cols.append(np.array([
                float(encoder.transform([value])[0]) if value in known else -1.0
                for value in values
            ], dtype=float))
        return np.column_stack(encoded_cols)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array(
                [f"x{i}" for i in range(self.n_features_in_)],
                dtype=object,
            )
        return np.asarray(input_features, dtype=object)

    @staticmethod
    def _as_2d(X) -> np.ndarray:
        matrix = np.asarray(X)
        if matrix.ndim == 1:
            return matrix.reshape(-1, 1)
        return matrix


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _truthy(v) -> bool:
    if v is True:
        return True
    if v is False or v is None:
        return False
    if isinstance(v, (int, float)) and v == 1:
        return True
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, partial):
        return {
            "func": _json_safe(value.func),
            "keywords": _json_safe(dict(value.keywords)),
        }
    if callable(value):
        return getattr(value, "__name__", str(value))
    return value


def _normalize_selection_method(raw) -> str:
    method = str(raw or "none").strip().lower()
    if method in ("selectkbest", "select-k-best", "k_best"):
        return "select_k_best"
    if method in ("selectpercentile", "select-percentile", "percentile"):
        return "select_percentile"
    return method if method in _SELECTION_METHODS else "none"


def _normalize_random_state(raw) -> int:
    if raw is None or str(raw).strip() == "":
        return _DEFAULT_RANDOM_STATE
    try:
        return int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError("random_state must be an integer.") from e


def _target_for_scoring(y: pd.Series, task_type: str) -> np.ndarray:
    if task_type == "regression":
        if pd.api.types.is_numeric_dtype(y):
            y_fit = pd.to_numeric(y, errors="coerce")
        else:
            y_fit = pd.to_numeric(y.astype("string").str.strip(), errors="coerce")
        if y_fit.isna().any():
            raise ValueError(
                "target_column must be numeric for regression (could not convert all values)."
            )
        return y_fit.to_numpy(dtype=float)

    if pd.api.types.is_numeric_dtype(y):
        return y.to_numpy()

    codes, _ = pd.factorize(y.astype(str))
    return codes.astype(float)


def _resolve_score_func(form_data: dict, task_type: str) -> Tuple[Callable, str, Optional[int]]:
    raw = _pick(form_data, "score_func", "scoreFunc")
    if raw:
        key = str(raw).strip().lower()
        if key not in _SCORE_FUNCS:
            raise ValueError(
                f'Unknown score_func "{raw}". '
                f'Use one of: {", ".join(sorted(_SCORE_FUNCS))}.'
            )
        if task_type == "classification" and key in _REGRESSION_SCORES:
            raise ValueError(f'score_func "{raw}" is for regression, not classification.')
        if task_type == "regression" and key in _CLASSIFICATION_SCORES:
            raise ValueError(f'score_func "{raw}" is for classification, not regression.')
    else:
        key = "f_classif" if task_type == "classification" else "f_regression"

    random_state = None
    base = _SCORE_FUNCS[key]
    if key in _MUTUAL_INFO_SCORES:
        random_state = _normalize_random_state(_pick(form_data, "random_state", "randomState"))
        return partial(base, random_state=random_state), key, random_state
    return base, key, random_state


def _build_feature_selector(
    form_data: dict,
    task_type: str,
    n_features: int,
) -> Tuple[str, Any, str, Optional[int]]:
    method = _normalize_selection_method(
        _pick(form_data, "selection_method", "selectionMethod", "method"),
    )
    if method == "none":
        raise ValueError("selection_method is none")

    score_func, score_key, random_state = _resolve_score_func(form_data, task_type)

    if method == "select_percentile":
        percentile = _pick(form_data, "percentile", default=25)
        try:
            percentile = float(percentile)
        except (TypeError, ValueError) as e:
            raise ValueError("percentile must be a number.") from e
        return (
            method,
            SelectPercentile(score_func=score_func, percentile=percentile),
            score_key,
            random_state,
        )

    k = _pick(form_data, "k", default=10)
    try:
        k = int(k)
    except (TypeError, ValueError) as e:
        raise ValueError("k must be an integer.") from e
    if k < 1:
        raise ValueError("k must be at least 1.")
    return (
        method,
        SelectKBest(score_func=score_func, k=min(k, n_features)),
        score_key,
        random_state,
    )


def _feature_scores(
    scores_arr: np.ndarray,
    feature_names: List[str],
    support: np.ndarray,
) -> List[Dict[str, Any]]:
    order = np.argsort(-np.nan_to_num(scores_arr, nan=-np.inf))
    rank_map = {int(idx): rank + 1 for rank, idx in enumerate(order)}
    rows = [
        {
            "feature": name,
            "score": _json_safe(scores_arr[i]),
            "rank": rank_map.get(i, len(feature_names)),
            "selected": bool(support[i]),
        }
        for i, name in enumerate(feature_names)
    ]
    rows.sort(key=lambda r: r["rank"])
    return rows


def _apply_feature_selection(
    transformed: np.ndarray,
    output_names: List[str],
    y: pd.Series,
    task_type: str,
    form_data: dict,
) -> Tuple[np.ndarray, List[str], Optional[Any], Optional[Dict[str, Any]]]:
    method = _normalize_selection_method(
        _pick(form_data, "selection_method", "selectionMethod", "method"),
    )
    if method == "none" or len(output_names) == 0:
        return transformed, output_names, None, None

    _, selector, score_key, random_state = _build_feature_selector(
        form_data,
        task_type,
        len(output_names),
    )
    selector.fit(transformed, _target_for_scoring(y, task_type))

    scores = selector.scores_
    if np.all(np.isnan(scores)):
        raise ValueError(
            "Feature selection produced no valid scores. "
            "Check that the target column has usable values for the selected task type."
        )

    support = selector.get_support()
    if not support.any():
        raise ValueError("Feature selector returned no features. Relax parameters or add columns.")

    selected_names = [n for n, keep in zip(output_names, support) if keep]
    selected_matrix = selector.transform(transformed)

    feature_selection = {
        "scores": _feature_scores(scores, output_names, support),
        "selector_params": _json_safe(selector.get_params()),
        "selection_method": method,
        "score_func": score_key,
        "random_state": random_state,
        "selection_scope": _SELECTION_SCOPE,
        "selection_limitation": _SELECTION_LIMITATION,
        "sklearn_version": sklearn.__version__,
        "status": "complete",
    }
    return selected_matrix, selected_names, selector, feature_selection


def _normalize_task_type(raw) -> Optional[str]:
    if raw is None or str(raw).strip() == "":
        return None
    task = str(raw).strip().lower()
    if task == "auto":
        return None
    return task if task in _TASK_TYPES else None


def _resolve_task_type(ml_config: Dict[str, Any]) -> str:
    task_type = _normalize_task_type(ml_config.get("task_type"))
    if task_type:
        return task_type
    raise ValueError(
        'task_type must be "classification" or "regression". '
        "Set it on an upstream node (e.g. Feature Selection)."
    )


def _get_parquet_collection() -> Collection:
    collection = Collection.objects.filter(name="Parquet").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    return root.add_child(name="Parquet")


def _get_models_collection() -> Collection:
    collection = Collection.objects.filter(name="Models").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    try:
        return root.add_child(name="Models")
    except Exception:
        fallback = Collection.objects.filter(name="Parquet").first()
        if fallback is not None:
            return fallback
        raise RuntimeError("Could not resolve a Wagtail collection for preprocessor artifacts.")


def _document_title(node_item: NodeItem, suffix: str = "") -> str:
    if suffix:
        return f"{node_item.html_id}_{suffix}"
    return node_item.html_id


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection = _get_parquet_collection()
    title = _document_title(node_item)
    parquet_filename = f"{title}.parquet"
    existing_doc = Document.objects.filter(title=title).first()
    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.collection = collection
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        return existing_doc

    return Document.objects.create(
        title=title,
        file=parquet_file,
        collection=collection,
    )


def _persist_preprocessor(node_item: NodeItem, artifact: dict) -> Document:
    buffer = io.BytesIO()
    joblib.dump(artifact, buffer)
    buffer.seek(0)

    collection = _get_models_collection()
    title = _document_title(node_item, "preprocessor")
    filename = f"{title}.joblib"
    existing = Document.objects.filter(title=title).first()
    content = ContentFile(buffer.read(), name=filename)

    if existing:
        existing.collection = collection
        existing.file.save(filename, content, save=True)
        return existing

    return Document.objects.create(title=title, file=content, collection=collection)


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _resolve_parquet_file_id(node_item: NodeItem, form_data: Optional[dict] = None) -> int:
    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get("parquet_file_id")
        if parquet_file_id is not None:
            return int(parquet_file_id)

    if form_data:
        input_data = form_data.get("input_data")
        if isinstance(input_data, dict) and input_data.get("parquet_file_id") is not None:
            return int(input_data["parquet_file_id"])

    raise ValueError("No input data. Connect this node to a data source and run the parent first.")


def _find_upstream_ml_config(node_item: NodeItem) -> Dict[str, Any]:
    node = node_item.parent
    while node:
        response = node.response_data or {}
        ml_config = response.get("ml_config")
        if isinstance(ml_config, dict) and ml_config.get("target_column"):
            return ml_config
        node = node.parent
    return {}


def _passthrough_columns(ml_config: Dict[str, Any]) -> List[str]:
    upstream = ml_config.get("passthrough_columns")
    if upstream:
        return [str(c).strip() for c in upstream if str(c).strip()]
    return []


def _resolve_target_column(ml_config: Dict[str, Any]) -> str:
    target = ml_config.get("target_column")
    if target and str(target).strip():
        return str(target).strip()
    raise ValueError(
        "target_column is required. Set it on an upstream node (e.g. Feature Selection)."
    )


def _resolve_feature_columns(
    df: pd.DataFrame,
    ml_config: Dict[str, Any],
    target: str,
) -> List[str]:
    selected = ml_config.get("selected_features")
    if selected:
        cols = [
            str(c) for c in selected
            if str(c) in df.columns and str(c) != target
        ]
        if not cols:
            raise ValueError("Upstream selected_features did not match any columns in the data.")
        return cols

    raise ValueError(
        "No input feature columns. Connect Feature Selection upstream so selected_features are available."
    )


def _split_column_types(df: pd.DataFrame, feature_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    numeric: List[str] = []
    categorical: List[str] = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def _numeric_scaler(form_data: dict) -> str:
    scaler = str(_pick(form_data, "numeric_scaler", "numericScaler", default="none")).strip().lower()
    return scaler if scaler in _NUMERIC_SCALERS else "none"


def _normalize_encoder_name(raw: Any) -> str:
    encoder = str(raw or "none").strip().lower()
    return encoder if encoder in _CATEGORICAL_ENCODERS else "none"


def _categorical_encoder(form_data: dict) -> str:
    return _normalize_encoder_name(
        _pick(form_data, "categorical_encoder", "categoricalEncoder", default="none"),
    )


def _categorical_encoders_map(form_data: dict, categorical_cols: Sequence[str]) -> Dict[str, str]:
    default = _categorical_encoder(form_data)
    raw = _pick(form_data, "categorical_encoders", "categoricalEncoders", default={})
    if not isinstance(raw, dict):
        raw = {}
    return {
        col: _normalize_encoder_name(raw.get(col, default))
        for col in categorical_cols
    }


def _cat_transformer_name(col: str) -> str:
    safe = re.sub(r"[^\w]+", "_", str(col)).strip("_") or "column"
    return f"cat_{safe}"


def _match_categorical_source_column(output_name: str, categorical_cols: Sequence[str]) -> Optional[str]:
    for col in sorted(categorical_cols, key=len, reverse=True):
        prefix = f"{_cat_transformer_name(col)}__"
        if output_name.startswith(prefix):
            return col
    if output_name.startswith("cat__"):
        rest = output_name[5:]
        for col in sorted(categorical_cols, key=len, reverse=True):
            if rest == col or rest.startswith(f"{col}_"):
                return col
    return None


def _build_encoder_step(encoder_name: str) -> Any:
    if encoder_name == "ordinal":
        return OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
    if encoder_name == "label":
        return _CategoricalLabelEncoder()
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
    )


def _build_categorical_pipeline_for_encoder(encoder_name: str) -> Pipeline:
    return Pipeline([("encoder", _build_encoder_step(encoder_name))])


def _build_numeric_pipeline(form_data: dict):
    scaler_name = _numeric_scaler(form_data)
    if scaler_name != "none":
        return Pipeline([("scaler", _SCALER_CLASSES[scaler_name]())])
    return "passthrough"


def _build_fitting_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str],
    form_data: dict,
) -> Pipeline:
    transformers: List[Tuple[str, Any, List[str]]] = []
    if numeric_cols:
        transformers.append(("num", _build_numeric_pipeline(form_data), numeric_cols))
    encoders_map = _categorical_encoders_map(form_data, categorical_cols)
    for col in categorical_cols:
        enc = encoders_map[col]
        if enc == "none":
            continue
        transformers.append((
            _cat_transformer_name(col),
            _build_categorical_pipeline_for_encoder(enc),
            [col],
        ))
    if not transformers:
        raise ValueError("No feature columns available for preprocessing.")

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
    steps: List[Tuple[str, Any]] = [("preprocess", column_transformer)]
    if _truthy(_pick(form_data, "drop_constant", "dropConstant", default=True)):
        threshold = _pick(form_data, "variance_threshold", "varianceThreshold", default=0.0)
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as e:
            raise ValueError("variance_threshold must be a number.") from e
        steps.append(("variance", VarianceThreshold(threshold=threshold)))
    return Pipeline(steps)


def _output_feature_names(pipeline: Pipeline) -> List[str]:
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    if "variance" in pipeline.named_steps:
        support = pipeline.named_steps["variance"].get_support()
        names = [name for name, keep in zip(names, support) if keep]
    return names


def _build_column_mapping(
    output_names: List[str],
    numeric_cols: List[str],
    categorical_cols: List[str],
    form_data: dict,
) -> List[Dict[str, Any]]:
    by_source: Dict[str, List[str]] = defaultdict(list)

    for name in output_names:
        if name.startswith("num__"):
            by_source[name[5:]].append(name)
            continue
        matched = _match_categorical_source_column(name, categorical_cols)
        if matched:
            by_source[matched].append(name)

    scaler = _numeric_scaler(form_data)
    encoders_map = _categorical_encoders_map(form_data, categorical_cols)
    mapping: List[Dict[str, Any]] = []

    for col in numeric_cols:
        transform = scaler if scaler != "none" else "passthrough"
        mapping.append({
            "source_column": col,
            "encoded_columns": by_source.get(col, [f"num__{col}"]),
            "transform": transform,
        })

    for col in categorical_cols:
        enc = encoders_map[col]
        if enc == "none":
            mapping.append({
                "source_column": col,
                "encoded_columns": [],
                "transform": "dropped (no encoder)",
            })
        else:
            transformer = _cat_transformer_name(col)
            mapping.append({
                "source_column": col,
                "encoded_columns": by_source.get(col, [f"{transformer}__{col}"]),
                "transform": enc,
            })

    return mapping


def _encode_target(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    form_data: dict,
) -> Tuple[Optional[LabelEncoder], np.ndarray]:
    if task_type != "classification":
        values = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError("Regression target must be numeric.")
        return None, values

    if not _truthy(_pick(form_data, "encode_target", "encodeTarget", default=True)):
        if not pd.api.types.is_numeric_dtype(df[target]):
            raise ValueError("Classification target must be numeric when encode_target is disabled.")
        return None, df[target].to_numpy()

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(df[target].astype(str))
    return encoder, encoded


def _assemble_output_frame(
    transformed: np.ndarray,
    output_names: List[str],
    source_df: pd.DataFrame,
    target: str,
    target_values: np.ndarray,
    passthrough_columns: List[str],
) -> pd.DataFrame:
    out = pd.DataFrame(transformed, columns=output_names, index=source_df.index)
    out[target] = target_values
    for col in passthrough_columns:
        if col in source_df.columns and col not in out.columns:
            out[col] = source_df[col].values
    cols = [*output_names, target, *[c for c in passthrough_columns if c in out.columns and c != target]]
    seen = set()
    ordered: List[str] = []
    for col in cols:
        if col not in seen:
            ordered.append(col)
            seen.add(col)
    return out[ordered]


def _build_ml_config(
    ml_config: Dict[str, Any],
    *,
    target: str,
    task_type: str,
    output_feature_names: List[str],
) -> Dict[str, Any]:
    """Pass through upstream ml_config; only replace selected_features with encoded output columns."""
    result = dict(ml_config)
    result["target_column"] = target
    result["task_type"] = task_type
    result["selected_features"] = output_feature_names
    result["status"] = "complete"
    return result


def _preprocess_config_from_form(
    form_data: dict,
    ml_config: Dict[str, Any],
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    selection_method = _normalize_selection_method(
        _pick(form_data, "selection_method", "selectionMethod", "method"),
    )
    cfg: Dict[str, Any] = {
        "mode": "fit",
        "target_column": ml_config.get("target_column"),
        "task_type": ml_config.get("task_type"),
        "numeric_scaler": _numeric_scaler(form_data),
        "categorical_encoder": _categorical_encoder(form_data),
        "encode_target": _truthy(_pick(form_data, "encode_target", "encodeTarget", default=True)),
        "drop_constant": _truthy(_pick(form_data, "drop_constant", "dropConstant", default=True)),
        "variance_threshold": _pick(form_data, "variance_threshold", "varianceThreshold", default=0.0),
        "selection_method": selection_method,
        "status": status,
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
    }
    if selection_method == "select_k_best":
        cfg["k"] = _pick(form_data, "k", default=10)
    elif selection_method == "select_percentile":
        cfg["percentile"] = _pick(form_data, "percentile", default=25)
    score_func = _pick(form_data, "score_func", "scoreFunc")
    if score_func:
        cfg["score_func"] = str(score_func).strip().lower()
    random_state = _pick(form_data, "random_state", "randomState")
    if random_state is not None:
        cfg["random_state"] = random_state
    return cfg


def _run_result_from_artifact(artifact: dict) -> Dict[str, Any]:
    return {
        "preprocess_config": artifact["config"],
        "column_mapping": artifact.get("column_mapping") or [],
        "ml_config": artifact.get("ml_config") or {},
    }


def execute_fit_preprocess(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
) -> Tuple[pd.DataFrame, dict]:
    ml_config = _find_upstream_ml_config(node_item)
    target = _resolve_target_column(ml_config)
    if target not in df.columns:
        raise ValueError(f"target_column '{target}' not found in data.")

    task_type = _resolve_task_type(ml_config)
    feature_cols = _resolve_feature_columns(df, ml_config, target)
    numeric_cols, categorical_cols = _split_column_types(df, feature_cols)

    pipeline = _build_fitting_pipeline(numeric_cols, categorical_cols, form_data)
    passthrough = _passthrough_columns(ml_config)
    # Carry the passthrough columns (an id column, typically) through the row
    # filtering below, so _assemble_output_frame can put them back on the
    # output. Selecting only target+features here used to drop them before it
    # ever saw them, which left the fit output without the id that inference
    # keeps (see _transform_inference_with_preprocessor in predict.py).
    carried = [
        col for col in passthrough
        if col in df.columns and col != target and col not in feature_cols
    ]
    work = df[[target, *feature_cols, *carried]].dropna(subset=[target]).copy()
    if work.empty:
        raise ValueError("No rows remain after dropping null targets.")

    X = work[feature_cols]
    pipeline.fit(X)

    output_names = _output_feature_names(pipeline)
    transformed = pipeline.transform(X)
    transformed, output_names, feature_selector, feature_selection_meta = _apply_feature_selection(
        transformed,
        output_names,
        work[target],
        task_type,
        form_data,
    )

    target_encoder, target_values = _encode_target(work, target, task_type, form_data)
    out_df = _assemble_output_frame(
        transformed,
        output_names,
        work,
        target,
        target_values,
        passthrough,
    )

    column_mapping = _build_column_mapping(output_names, numeric_cols, categorical_cols, form_data)
    preprocess_config = _preprocess_config_from_form(form_data, ml_config, status="complete")
    preprocess_config.update({
        "target_column": target,
        "task_type": task_type,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "categorical_encoders": _categorical_encoders_map(form_data, categorical_cols),
        "output_feature_names": output_names,
        "n_output_features": len(output_names),
        "n_rows": len(out_df),
    })
    if feature_selection_meta:
        preprocess_config["feature_selection"] = feature_selection_meta

    artifact = {
        "pipeline": pipeline,
        "feature_selector": feature_selector,
        "target_encoder": target_encoder,
        "target_column": target,
        "feature_columns": feature_cols,
        "passthrough_columns": passthrough,
        "output_feature_names": output_names,
        "column_mapping": column_mapping,
        "config": preprocess_config,
        "ml_config": _build_ml_config(
            ml_config,
            target=target,
            task_type=task_type,
            output_feature_names=output_names,
        ),
    }
    return out_df, artifact


def _build_response_data(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    out_doc: Document,
    *,
    preprocessor_doc: Optional[Document] = None,
    run_result: Optional[Dict[str, Any]] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

    result: Dict[str, Any] = {
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
        "plotly_figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
    }
    if message:
        result["message"] = message

    if run_result:
        preprocess_config = _json_safe(run_result.get("preprocess_config") or {})
        column_mapping = _json_safe(run_result.get("column_mapping") or [])
        if run_result.get("ml_config"):
            result["ml_config"] = _json_safe(run_result["ml_config"])
    else:
        ml_config = _find_upstream_ml_config(node_item)
        preprocess_config = _json_safe(_preprocess_config_from_form(form_data, ml_config, status=status))
        column_mapping = []

    if preprocessor_doc is not None:
        result["preprocessor_file_id"] = preprocessor_doc.id
        result["preprocessor_file_url"] = preprocessor_doc.file.url
        result["preprocessor_file_title"] = preprocessor_doc.title

    result["preprocess_config"] = preprocess_config
    result["column_mapping"] = column_mapping
    return result


def _empty_response(message: str) -> dict:
    preprocess_config = {
        "mode": "fit",
        "target_column": None,
        "task_type": "auto",
        "status": "unavailable",
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
    }
    return {
        "message": message,
        "preprocess_config": preprocess_config,
        "column_mapping": [],
    }


def init_preprocess_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy parent parquet metadata; preprocessing not run yet."""
    if not node_item.parent:
        return _empty_response("No parent connected.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        return _empty_response("Run the parent node first.")

    try:
        df = _load_dataframe(int(parquet_file_id))
    except Document.DoesNotExist:
        return _empty_response("Parent parquet document not found.")

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    out_doc = _persist_parquet(node_item, df)
    return _build_response_data(
        df,
        form_data,
        node_item,
        out_doc,
        status="not_executed",
        message="Preprocessor not fitted yet. Run the node to fit on train data.",
    )


def preprocess(form_data: dict) -> dict:
    """Load parquet → fit preprocessor → persist parquet + preprocessor artifact."""
    try:
        node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")
        node_item = NodeItem.objects.get(id=node_item_id)

        parquet_file_id = _resolve_parquet_file_id(node_item, form_data)
        df = _load_dataframe(parquet_file_id)

        out_df, artifact = execute_fit_preprocess(df, form_data, node_item)
        preprocessor_doc = _persist_preprocessor(node_item, artifact)
        run_result = _run_result_from_artifact(artifact)

        out_doc = _persist_parquet(node_item, out_df)
        return _build_response_data(
            out_df,
            form_data,
            node_item,
            out_doc,
            preprocessor_doc=preprocessor_doc,
            run_result=run_result,
        )
    except Document.DoesNotExist:
        raise ValueError("Parquet or preprocessor document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
