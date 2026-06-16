"""
Preprocess node — sklearn ColumnTransformer + Pipeline for ML-ready features.

Fit mode (default): fit on the connected train parquet only, persist preprocessor + transformed parquet.
Transform-only mode: apply a fitted preprocessor from preprocessor_file_id (test / predict paths).

formData (snake_case; camelCase aliases accepted):
  - node_item_id, mode (fit|transform_only), target_column, task_type
  - feature_columns, exclude_columns, id_column
  - numeric_impute_strategy (median|mean), numeric_scaler (none|standard|robust|minmax)
  - categorical_encoder (onehot|ordinal), categorical_impute_fill_value
  - encode_target (bool), drop_constant (bool), variance_threshold
  - preprocessor_file_id (required for transform_only when not on upstream response)

response_data:
  - parquet_file_id — transformed model-ready parquet in Wagtail Parquet collection
  - preprocessor_file_id — fitted artifact (joblib) in Models collection (fit mode only)
  - preprocess_config / preprocessConfig, column_mapping / columnMapping
  - stats, plotly_figure (preview table), ml_config / mlConfig pass-through
"""
from __future__ import annotations

import io
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from django.core.files.base import ContentFile
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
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

_MODES = frozenset({"fit", "transform_only"})
_TASK_TYPES = frozenset({"classification", "regression", "auto"})
_NUMERIC_IMPUTE = frozenset({"median", "mean"})
_NUMERIC_SCALERS = frozenset({"none", "standard", "robust", "minmax"})
_CATEGORICAL_ENCODERS = frozenset({"onehot", "ordinal"})

_SCALER_CLASSES = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}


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
    return value


def _normalize_mode(raw) -> str:
    mode = str(raw or "fit").strip().lower()
    if mode in ("transform", "transform-only", "transformonly"):
        return "transform_only"
    return mode if mode in _MODES else "fit"


def _normalize_task_type(raw, *, default: str = "auto") -> str:
    task = str(raw or default).strip().lower()
    return task if task in _TASK_TYPES else default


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
        existing_doc.save(update_fields=["collection"])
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
        existing.save(update_fields=["collection"])
        return existing

    return Document.objects.create(title=title, file=content, collection=collection)


def delete_preprocess_artifacts(node_item: NodeItem) -> None:
    Document.objects.filter(title=_document_title(node_item)).delete()
    Document.objects.filter(title=_document_title(node_item, "preprocessor")).delete()


delete_preprocessing_artifacts = delete_preprocess_artifacts


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _load_preprocessor_artifact(preprocessor_file_id: int) -> dict:
    doc = Document.objects.get(id=preprocessor_file_id)
    with doc.file.open(mode="rb") as f:
        artifact = joblib.load(f)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid preprocessor artifact.")
    return artifact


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


def _resolve_preprocessor_file_id(node_item: NodeItem, form_data: dict) -> int:
    explicit = _pick(form_data, "preprocessor_file_id", "preprocessorFileId")
    if explicit is not None:
        return int(explicit)

    for ancestor in node_item.get_ancestors():
        response = ancestor.response_data or {}
        pid = response.get("preprocessor_file_id") or response.get("preprocessorFileId")
        if pid is not None:
            return int(pid)

    raise ValueError(
        "transform_only mode requires preprocessor_file_id from a fitted preprocess node on the train branch."
    )


def _find_upstream_ml_config(node_item: NodeItem) -> Dict[str, Any]:
    node = node_item.parent
    while node:
        response = node.response_data or {}
        ml_config = response.get("ml_config") or response.get("mlConfig")
        if isinstance(ml_config, dict) and ml_config.get("target_column"):
            return ml_config
        node = node.parent
    return {}


def _passthrough_columns(form_data: dict) -> List[str]:
    cols: List[str] = []
    id_col = _pick(form_data, "id_column", "idColumn")
    if id_col and str(id_col).strip():
        cols.append(str(id_col).strip())
    return cols


def _exclude_columns(form_data: dict) -> List[str]:
    exclude = _pick(form_data, "exclude_columns", "excludeColumns") or []
    if isinstance(exclude, str):
        exclude = [c.strip() for c in exclude.split(",") if c.strip()]
    return [str(c).strip() for c in exclude if str(c).strip()]


def _resolve_target_column(form_data: dict, node_item: NodeItem) -> str:
    target = _pick(form_data, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    ml_config = _find_upstream_ml_config(node_item)
    target = ml_config.get("target_column")
    if target:
        return str(target)
    raise ValueError("target_column is required.")


def _resolve_feature_columns(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    target: str,
) -> List[str]:
    passthrough = set(_passthrough_columns(form_data))
    exclude = set(_exclude_columns(form_data))
    skip = passthrough | exclude | {target}

    explicit = _pick(form_data, "feature_columns", "featureColumns")
    if explicit is not None:
        if not isinstance(explicit, list):
            raise ValueError("feature_columns must be a list.")
        return [str(c) for c in explicit if str(c) in df.columns and str(c) not in skip]

    ml_config = _find_upstream_ml_config(node_item)
    selected = ml_config.get("selected_features")
    if selected:
        return [str(c) for c in selected if str(c) in df.columns and str(c) not in skip]

    return [c for c in df.columns if c not in skip]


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


def _numeric_impute_strategy(form_data: dict) -> str:
    strategy = str(
        _pick(form_data, "numeric_impute_strategy", "numericImputeStrategy", default="median")
    ).strip().lower()
    return strategy if strategy in _NUMERIC_IMPUTE else "median"


def _numeric_scaler(form_data: dict) -> str:
    scaler = str(_pick(form_data, "numeric_scaler", "numericScaler", default="none")).strip().lower()
    return scaler if scaler in _NUMERIC_SCALERS else "none"


def _categorical_encoder(form_data: dict) -> str:
    encoder = str(
        _pick(form_data, "categorical_encoder", "categoricalEncoder", default="onehot")
    ).strip().lower()
    return encoder if encoder in _CATEGORICAL_ENCODERS else "onehot"


def _build_numeric_pipeline(form_data: dict) -> Pipeline:
    steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy=_numeric_impute_strategy(form_data))),
    ]
    scaler_name = _numeric_scaler(form_data)
    if scaler_name != "none":
        steps.append(("scaler", _SCALER_CLASSES[scaler_name]()))
    return Pipeline(steps)


def _build_categorical_pipeline(form_data: dict) -> Pipeline:
    fill_value = _pick(form_data, "categorical_impute_fill_value", "categoricalImputeFillValue", default="missing")
    encoder_name = _categorical_encoder(form_data)
    if encoder_name == "ordinal":
        encoder: Any = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
    else:
        encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=fill_value)),
        ("encoder", encoder),
    ])


def _build_fitting_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str],
    form_data: dict,
) -> Pipeline:
    transformers: List[Tuple[str, Any, List[str]]] = []
    if numeric_cols:
        transformers.append(("num", _build_numeric_pipeline(form_data), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", _build_categorical_pipeline(form_data), categorical_cols))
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
    pipeline: Pipeline,
    numeric_cols: List[str],
    categorical_cols: List[str],
    form_data: dict,
) -> List[Dict[str, Any]]:
    output_names = _output_feature_names(pipeline)
    by_source: Dict[str, List[str]] = defaultdict(list)

    for name in output_names:
        if name.startswith("num__"):
            by_source[name[5:]].append(name)
            continue
        if name.startswith("cat__"):
            rest = name[5:]
            matched = None
            for col in sorted(categorical_cols, key=len, reverse=True):
                if rest == col or rest.startswith(f"{col}_"):
                    matched = col
                    break
            if matched:
                by_source[matched].append(name)
            else:
                by_source[rest].append(name)

    numeric_strategy = _numeric_impute_strategy(form_data)
    scaler = _numeric_scaler(form_data)
    cat_encoder = _categorical_encoder(form_data)
    mapping: List[Dict[str, Any]] = []

    for col in numeric_cols:
        transform = f"impute_{numeric_strategy}"
        if scaler != "none":
            transform += f"+{scaler}"
        mapping.append({
            "source_column": col,
            "encoded_columns": by_source.get(col, [f"num__{col}"]),
            "transform": transform,
        })

    for col in categorical_cols:
        mapping.append({
            "source_column": col,
            "encoded_columns": by_source.get(col, [f"cat__{col}"]),
            "transform": f"impute_constant+{cat_encoder}",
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


def _apply_target_encoding(
    df: pd.DataFrame,
    target: str,
    artifact: dict,
) -> np.ndarray:
    encoder = artifact.get("target_encoder")
    if encoder is not None:
        return encoder.transform(df[target].astype(str))
    values = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("Target column must be numeric for this preprocessor.")
    return values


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


def _preprocess_config_from_form(
    form_data: dict,
    node_item: NodeItem,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    ml_config = _find_upstream_ml_config(node_item)
    return {
        "mode": _normalize_mode(_pick(form_data, "mode", default="fit")),
        "target_column": _pick(form_data, "target_column", "targetColumn") or ml_config.get("target_column"),
        "task_type": _normalize_task_type(_pick(form_data, "task_type", "taskType")),
        "numeric_impute_strategy": _numeric_impute_strategy(form_data),
        "numeric_scaler": _numeric_scaler(form_data),
        "categorical_encoder": _categorical_encoder(form_data),
        "encode_target": _truthy(_pick(form_data, "encode_target", "encodeTarget", default=True)),
        "drop_constant": _truthy(_pick(form_data, "drop_constant", "dropConstant", default=True)),
        "variance_threshold": _pick(form_data, "variance_threshold", "varianceThreshold", default=0.0),
        "status": status,
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
    }


def execute_fit_preprocess(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
) -> Tuple[pd.DataFrame, dict, Dict[str, Any]]:
    target = _resolve_target_column(form_data, node_item)
    if target not in df.columns:
        raise ValueError(f"target_column '{target}' not found in data.")

    ml_config = _find_upstream_ml_config(node_item)
    task_type = _normalize_task_type(
        _pick(form_data, "task_type", "taskType") or ml_config.get("task_type"),
    )
    if task_type == "auto":
        if pd.api.types.is_numeric_dtype(df[target]):
            task_type = "regression"
        else:
            task_type = "classification"

    feature_cols = _resolve_feature_columns(df, form_data, node_item, target)
    numeric_cols, categorical_cols = _split_column_types(df, feature_cols)
    if not numeric_cols and not categorical_cols:
        raise ValueError("No feature columns available for preprocessing.")

    pipeline = _build_fitting_pipeline(numeric_cols, categorical_cols, form_data)
    work = df[[target, *feature_cols]].dropna(subset=[target]).copy()
    if work.empty:
        raise ValueError("No rows remain after dropping null targets.")

    X = work[feature_cols]
    pipeline.fit(X)

    output_names = _output_feature_names(pipeline)
    transformed = pipeline.transform(X)
    target_encoder, target_values = _encode_target(work, target, task_type, form_data)
    passthrough = _passthrough_columns(form_data)
    out_df = _assemble_output_frame(
        transformed,
        output_names,
        work,
        target,
        target_values,
        passthrough,
    )

    column_mapping = _build_column_mapping(pipeline, numeric_cols, categorical_cols, form_data)
    preprocess_config = _preprocess_config_from_form(form_data, node_item, status="complete")
    preprocess_config.update({
        "target_column": target,
        "task_type": task_type,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "output_feature_names": output_names,
        "n_output_features": len(output_names),
        "n_rows": len(out_df),
    })

    artifact = {
        "pipeline": pipeline,
        "target_encoder": target_encoder,
        "target_column": target,
        "task_type": task_type,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "feature_columns": feature_cols,
        "passthrough_columns": passthrough,
        "output_feature_names": output_names,
        "column_mapping": column_mapping,
        "config": preprocess_config,
        "sklearn_version": sklearn.__version__,
    }

    extra = {
        "preprocess_config": preprocess_config,
        "column_mapping": column_mapping,
        "ml_config": {
            "target_column": target,
            "task_type": task_type,
            "selected_features": output_names,
            "candidate_features": feature_cols,
            "n_selected": len(output_names),
            "n_candidates": len(feature_cols),
            "status": "complete",
        },
    }
    return out_df, artifact, extra


def execute_transform_only(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    artifact: dict,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    target = artifact["target_column"]
    if target not in df.columns:
        raise ValueError(f"target_column '{target}' not found in data.")

    feature_cols = artifact["feature_columns"]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing for transform: {missing}")

    pipeline = artifact["pipeline"]
    work = df[[target, *feature_cols]].dropna(subset=[target]).copy()
    if work.empty:
        raise ValueError("No rows remain after dropping null targets.")

    transformed = pipeline.transform(work[feature_cols])
    output_names = artifact["output_feature_names"]
    target_values = _apply_target_encoding(work, target, artifact)
    out_df = _assemble_output_frame(
        transformed,
        output_names,
        work,
        target,
        target_values,
        artifact.get("passthrough_columns", []),
    )

    preprocess_config = dict(artifact.get("config") or {})
    preprocess_config.update({
        "mode": "transform_only",
        "status": "complete",
        "n_output_features": len(output_names),
        "n_rows": len(out_df),
        "source_preprocessor_file_id": _pick(form_data, "preprocessor_file_id", "preprocessorFileId"),
    })

    extra = {
        "preprocess_config": preprocess_config,
        "column_mapping": artifact.get("column_mapping", []),
        "ml_config": {
            "target_column": target,
            "task_type": artifact.get("task_type"),
            "selected_features": output_names,
            "candidate_features": feature_cols,
            "n_selected": len(output_names),
            "n_candidates": len(feature_cols),
            "status": "complete",
        },
    }
    return out_df, extra


def _build_response_data(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    out_doc: Document,
    *,
    preprocessor_doc: Optional[Document] = None,
    extra: Optional[Dict[str, Any]] = None,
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
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
    }
    if message:
        result["message"] = message

    preprocess_config = _preprocess_config_from_form(form_data, node_item, status=status)
    column_mapping: List[Dict[str, Any]] = []
    if extra:
        if extra.get("preprocess_config"):
            preprocess_config.update(extra["preprocess_config"])
        column_mapping = extra.get("column_mapping") or []
        if extra.get("ml_config"):
            result["ml_config"] = _json_safe(extra["ml_config"])
            result["mlConfig"] = result["ml_config"]

    if preprocessor_doc is not None:
        result["preprocessor_file_id"] = preprocessor_doc.id
        result["preprocessor_file_url"] = preprocessor_doc.file.url
        result["preprocessor_file_title"] = preprocessor_doc.title

    result["preprocess_config"] = _json_safe(preprocess_config)
    result["preprocessConfig"] = result["preprocess_config"]
    result["column_mapping"] = _json_safe(column_mapping)
    result["columnMapping"] = result["column_mapping"]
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
        "preprocessConfig": preprocess_config,
        "column_mapping": [],
        "columnMapping": [],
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


def run_preprocess(form_data: dict) -> dict:
    """Load parquet → fit or transform → persist parquet (+ preprocessor in fit mode)."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    parquet_file_id = _resolve_parquet_file_id(node_item, form_data)
    df = _load_dataframe(parquet_file_id)
    mode = _normalize_mode(_pick(form_data, "mode", default="fit"))

    preprocessor_doc = None
    if mode == "transform_only":
        preprocessor_id = _resolve_preprocessor_file_id(node_item, form_data)
        artifact = _load_preprocessor_artifact(preprocessor_id)
        out_df, extra = execute_transform_only(df, form_data, node_item, artifact)
        extra["preprocess_config"]["source_preprocessor_file_id"] = preprocessor_id
    else:
        out_df, artifact, extra = execute_fit_preprocess(df, form_data, node_item)
        preprocessor_doc = _persist_preprocessor(node_item, artifact)

    out_doc = _persist_parquet(node_item, out_df)
    return _build_response_data(
        out_df,
        form_data,
        node_item,
        out_doc,
        preprocessor_doc=preprocessor_doc,
        extra=extra,
        status="complete",
    )


def preprocess(form_data: dict) -> dict:
    """Dispatcher entry (original_id: preprocess | Preprocess)."""
    try:
        return run_preprocess(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet or preprocessor document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e


init_preprocessing_from_parent = init_preprocess_from_parent
run_preprocessing = run_preprocess
preprocessing = preprocess
