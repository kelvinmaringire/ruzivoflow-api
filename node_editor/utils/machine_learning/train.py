"""
Train node — LightGBM classifier or regressor on upstream train parquet only.

Expects preprocessed train data (numeric features and target). Encoding and
held-out evaluation belong in separate preprocessing / evaluate nodes.

formData:
  - node_item_id, task_type (classification|regression), target_column
  - n_estimators, learning_rate, max_depth, num_leaves, min_child_samples,
    subsample, colsample_bytree, class_weight, early_stopping_rounds, use_early_stopping
  - preprocessor_file_id (optional pass-through reference)

response_data:
  - model_file_id — native LightGBM booster (.txt)
  - parquet_file_id — train parquet persisted as a Wagtail Document for this node
  - train_config / trainConfig, training_metrics (fit loss curves only), plotly_figure (learning curve)
"""
from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from django.core.files.base import ContentFile
from lightgbm import LGBMClassifier, LGBMRegressor
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem

_TASK_TYPES = frozenset({"classification", "regression"})

_DEFAULT_HYPERPARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": -1,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "class_weight": None,
    "early_stopping_rounds": 10,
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
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    return value


def _normalize_task_type(raw) -> Optional[str]:
    if raw is None or str(raw).strip() == "":
        return None
    task = str(raw).strip().lower()
    return task if task in _TASK_TYPES else None


def _float_param(form_data: dict, *keys, default: float) -> float:
    raw = _pick(form_data, *keys, default=default)
    try:
        return float(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be a number.") from e


def _int_param(form_data: dict, *keys, default: int) -> int:
    raw = _pick(form_data, *keys, default=default)
    try:
        return int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be an integer.") from e


def _get_parquet_collection() -> Collection:
    collection = Collection.objects.filter(name="Parquet").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    return root.add_child(name="Parquet")


def _get_models_collection() -> Collection:
    """Return the Wagtail Models collection, or Parquet as a stable fallback."""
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
        raise RuntimeError("Could not create or resolve a Wagtail collection for model artifacts.")


def _model_document_title(node_item: NodeItem) -> str:
    return f"{node_item.html_id}_model"


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection = _get_parquet_collection()
    title = node_item.html_id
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


def _persist_model(node_item: NodeItem, model) -> Document:
    model_str = model.booster_.model_to_string()
    collection = _get_models_collection()
    title = _model_document_title(node_item)
    filename = f"{title}.txt"

    existing = Document.objects.filter(title=title).first()
    content = ContentFile(model_str.encode("utf-8"), name=filename)

    if existing:
        existing.collection = collection
        existing.file.save(filename, content, save=True)
        existing.save(update_fields=["collection"])
        return existing

    return Document.objects.create(title=title, file=content, collection=collection)


def delete_train_artifacts(node_item: NodeItem) -> None:
    """Delete saved train parquet and model documents for this node."""
    Document.objects.filter(title=node_item.html_id).delete()
    Document.objects.filter(title=_model_document_title(node_item)).delete()


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _resolve_train_parquet_id(node_item: NodeItem, form_data: Optional[dict] = None) -> int:
    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get("parquet_file_id")
        if parquet_file_id is not None:
            return int(parquet_file_id)

    if form_data:
        input_data = form_data.get("input_data")
        if isinstance(input_data, dict) and input_data.get("parquet_file_id") is not None:
            return int(input_data["parquet_file_id"])

    raise ValueError("No train data. Connect to a Split Data node and run it first.")


def _resolve_validation_parquet_id(node_item: NodeItem) -> Optional[int]:
    """Holdout parquet from split_data parent — used only for early stopping, never for fit."""
    parent = node_item.parent
    if not parent or not parent.response_data:
        return None
    test_id = parent.response_data.get("test_parquet_file_id")
    if test_id is None:
        return None
    split_cfg = parent.response_data.get("split_config") or parent.response_data.get("splitConfig") or {}
    if split_cfg.get("status") != "complete":
        return None
    return int(test_id)


def _find_upstream_ml_config(node_item: NodeItem) -> Dict[str, Any]:
    node = node_item.parent
    while node:
        response = node.response_data or {}
        ml_config = response.get("ml_config") or response.get("mlConfig")
        if isinstance(ml_config, dict) and ml_config.get("target_column"):
            return ml_config
        node = node.parent
    return {}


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
    node_item: NodeItem,
    target: str,
) -> List[str]:
    ml_config = _find_upstream_ml_config(node_item)
    selected = ml_config.get("selected_features")
    if selected:
        return [str(c) for c in selected if str(c) in df.columns and str(c) != target]

    return [
        c
        for c in df.columns
        if c != target and pd.api.types.is_numeric_dtype(df[c])
    ]


def _prepare_xy(
    df: pd.DataFrame,
    target: str,
    feature_cols: List[str],
    task_type: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    missing = [c for c in [target, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in train data: {missing}")
    if not feature_cols:
        raise ValueError("No feature columns available for training.")

    work = df[[target, *feature_cols]].copy()
    work = work.dropna(subset=[target, *feature_cols])
    if work.empty:
        raise ValueError("No rows remain after dropping nulls in target and features.")

    X = work[feature_cols]
    y_raw = work[target]

    if task_type == "classification":
        if not pd.api.types.is_numeric_dtype(y_raw):
            raise ValueError(
                "Classification target must be numeric. Encode labels in a preprocessing node."
            )
        y = y_raw.to_numpy()
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        if np.isnan(y).any():
            raise ValueError("Regression target must be numeric.")

    return X, y


def _hyperparameters(form_data: dict, task_type: str) -> Dict[str, Any]:
    class_weight = _pick(form_data, "class_weight", "classWeight")
    if class_weight is not None and str(class_weight).strip().lower() in ("", "none", "null"):
        class_weight = None

    params = {
        "n_estimators": _int_param(
            form_data, "n_estimators", "nEstimators", default=_DEFAULT_HYPERPARAMS["n_estimators"],
        ),
        "learning_rate": _float_param(
            form_data, "learning_rate", "learningRate", default=_DEFAULT_HYPERPARAMS["learning_rate"],
        ),
        "max_depth": _int_param(
            form_data, "max_depth", "maxDepth", default=_DEFAULT_HYPERPARAMS["max_depth"],
        ),
        "num_leaves": _int_param(
            form_data, "num_leaves", "numLeaves", default=_DEFAULT_HYPERPARAMS["num_leaves"],
        ),
        "min_child_samples": _int_param(
            form_data,
            "min_child_samples",
            "minChildSamples",
            default=_DEFAULT_HYPERPARAMS["min_child_samples"],
        ),
        "subsample": _float_param(
            form_data, "subsample", default=_DEFAULT_HYPERPARAMS["subsample"],
        ),
        "colsample_bytree": _float_param(
            form_data,
            "colsample_bytree",
            "colsampleBytree",
            default=_DEFAULT_HYPERPARAMS["colsample_bytree"],
        ),
        "random_state": _int_param(form_data, "random_state", "randomState", default=42),
    }
    if task_type == "classification" and class_weight is not None:
        params["class_weight"] = class_weight
    return params


def _build_model(task_type: str, params: Dict[str, Any]):
    if task_type == "classification":
        return LGBMClassifier(**params, verbosity=-1)
    return LGBMRegressor(**params, verbosity=-1)


def _eval_history_summary(model) -> Dict[str, Any]:
    """LightGBM fit diagnostics only — held-out metrics belong in an evaluate node."""
    history: Dict[str, List[float]] = {}
    evals = getattr(model, "evals_result_", None) or {}
    for dataset_name, metrics in evals.items():
        for metric_name, values in metrics.items():
            key = f"{dataset_name}_{metric_name}"
            history[key] = [_json_safe(v) for v in values]
    best_iteration = getattr(model, "best_iteration_", None)
    return {
        "eval_history": history,
        "best_iteration": _json_safe(best_iteration),
        "status": "complete",
    }


def _dark_layout(**kwargs) -> dict:
    base = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=56, r=24, t=48, b=48),
        autosize=True,
    )
    base.update(kwargs)
    return base


def _format_eval_series_label(key: str) -> str:
    """Turn eval_history keys like train_binary_logloss into readable legend labels."""
    if "_" not in key:
        return key.replace("_", " ")
    dataset, metric = key.split("_", 1)
    return f"{dataset.title()} · {metric.replace('_', ' ')}"


def _training_curve_figure(training_metrics: Dict[str, Any]) -> dict:
    """Line chart of LightGBM training metrics by boosting round."""
    history = training_metrics.get("eval_history") or {}
    if not isinstance(history, dict) or not history:
        return {"data": [], "layout": {}}

    palette = {
        "train": "#818cf8",
        "valid": "#22d3ee",
    }
    fig = go.Figure()
    for key in sorted(history.keys()):
        values = history.get(key) or []
        if not isinstance(values, list) or not values:
            continue
        y = [_json_safe(v) for v in values]
        if all(v is None for v in y):
            continue
        rounds = list(range(1, len(y) + 1))
        dataset = key.split("_", 1)[0] if "_" in key else "train"
        fig.add_trace(go.Scatter(
            x=rounds,
            y=y,
            mode="lines",
            name=_format_eval_series_label(key),
            line=dict(color=palette.get(dataset)),
        ))

    if not fig.data:
        return {"data": [], "layout": {}}

    best_iteration = training_metrics.get("best_iteration")
    layout_kwargs = _dark_layout(
        title="Training learning curve",
        xaxis_title="Boosting round",
        yaxis_title="Metric value",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )
    if best_iteration is not None and int(best_iteration) > 0:
        layout_kwargs["shapes"] = [{
            "type": "line",
            "x0": int(best_iteration),
            "x1": int(best_iteration),
            "y0": 0,
            "y1": 1,
            "yref": "paper",
            "line": {"color": "rgba(248, 250, 252, 0.35)", "dash": "dash", "width": 1},
        }]
        layout_kwargs["annotations"] = [{
            "x": int(best_iteration),
            "y": 1,
            "yref": "paper",
            "text": f"Best round {int(best_iteration)}",
            "showarrow": False,
            "yanchor": "bottom",
            "font": {"color": "#e2e8f0", "size": 11},
        }]

    fig.update_layout(**layout_kwargs)
    return _json_safe(fig.to_plotly_json())


def _train_config_from_form(
    form_data: dict,
    node_item: NodeItem,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    ml_config = _find_upstream_ml_config(node_item)
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    target = _pick(form_data, "target_column", "targetColumn") or ml_config.get("target_column")

    return {
        "task_type": task_type,
        "target_column": str(target).strip() if target else None,
        "feature_names": ml_config.get("selected_features") or [],
        "hyperparameters": {
            k: _pick(form_data, k, default=v) for k, v in _DEFAULT_HYPERPARAMS.items()
        },
        "use_early_stopping": _truthy(_pick(form_data, "use_early_stopping", "useEarlyStopping")),
        "preprocessor_file_id": _pick(form_data, "preprocessor_file_id", "preprocessorFileId"),
        "status": status,
        "library": "lightgbm",
        "lightgbm_version": lgb.__version__,
    }


def execute_train(
    train_df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    *,
    valid_df: Optional[pd.DataFrame] = None,
) -> Tuple[Any, Dict[str, Any]]:
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    if not task_type:
        raise ValueError('task_type must be "classification" or "regression".')

    target = _resolve_target_column(form_data, node_item)
    feature_cols = _resolve_feature_columns(train_df, node_item, target)
    X_train, y_train = _prepare_xy(train_df, target, feature_cols, task_type)
    params = _hyperparameters(form_data, task_type)
    model = _build_model(task_type, params)

    use_early_stopping = _truthy(_pick(form_data, "use_early_stopping", "useEarlyStopping"))
    early_stopping_rounds = _int_param(
        form_data,
        "early_stopping_rounds",
        "earlyStoppingRounds",
        default=_DEFAULT_HYPERPARAMS["early_stopping_rounds"],
    )

    eval_set = [(X_train, y_train)]
    eval_names = ["train"]
    callbacks = []

    if use_early_stopping and valid_df is not None:
        X_valid, y_valid = _prepare_xy(valid_df, target, feature_cols, task_type)
        eval_set.append((X_valid, y_valid))
        eval_names.append("valid")
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

    fit_kwargs: Dict[str, Any] = {
        "eval_set": eval_set,
        "eval_names": eval_names,
    }
    if callbacks:
        fit_kwargs["callbacks"] = callbacks

    model.fit(X_train, y_train, **fit_kwargs)

    training_metrics = _eval_history_summary(model)
    training_curve_figure = _training_curve_figure(training_metrics)

    preprocessor_file_id = _pick(form_data, "preprocessor_file_id", "preprocessorFileId")
    if preprocessor_file_id is None:
        node = node_item.parent
        while node and preprocessor_file_id is None:
            rd = node.response_data or {}
            preprocessor_file_id = rd.get("preprocessor_file_id") or rd.get("preprocessorFileId")
            node = node.parent

    train_config = {
        "task_type": task_type,
        "target_column": target,
        "feature_names": feature_cols,
        "hyperparameters": params,
        "use_early_stopping": use_early_stopping and valid_df is not None,
        "early_stopping_rounds": early_stopping_rounds if use_early_stopping else None,
        "preprocessor_file_id": preprocessor_file_id,
        "status": "complete",
        "library": "lightgbm",
        "lightgbm_version": lgb.__version__,
        "model_format": "txt",
    }

    extra = {
        "train_config": train_config,
        "training_metrics": training_metrics,
        "training_curve_figure": training_curve_figure,
    }
    return model, extra


def _build_response_data(
    node_item: NodeItem,
    form_data: dict,
    train_parquet_id: int,
    model_doc: Optional[Document] = None,
    extra: Optional[Dict[str, Any]] = None,
    *,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    train_doc = Document.objects.get(id=train_parquet_id)
    train_df = _load_dataframe(train_parquet_id)

    result: Dict[str, Any] = {
        "parquet_file_id": train_doc.id,
        "parquet_file_url": train_doc.file.url,
        "parquet_file_title": train_doc.title,
        "stats": {
            "rows": len(train_df),
            "columns": len(train_df.columns),
            "column_names": list(train_df.columns),
        },
    }
    if message:
        result["message"] = message
    if model_doc is not None:
        result["model_file_id"] = model_doc.id
        result["model_file_url"] = model_doc.file.url
        result["model_file_title"] = model_doc.title

    train_config = _train_config_from_form(form_data, node_item, status=status)
    if extra:
        if extra.get("train_config"):
            train_config.update(extra["train_config"])
        if extra.get("training_metrics"):
            result["training_metrics"] = _json_safe(extra["training_metrics"])
        if extra.get("training_curve_figure"):
            fig = _json_safe(extra["training_curve_figure"])
            result["plotly_figure"] = fig
            result["figure"] = fig
        if train_config.get("feature_names"):
            result["feature_names"] = train_config["feature_names"]
        if train_config.get("task_type"):
            result["task_type"] = train_config["task_type"]

    result["train_config"] = _json_safe(train_config)
    result["trainConfig"] = result["train_config"]
    return result


def _empty_response(message: str) -> dict:
    train_config = {
        "task_type": None,
        "target_column": None,
        "feature_names": [],
        "hyperparameters": dict(_DEFAULT_HYPERPARAMS),
        "use_early_stopping": False,
        "preprocessor_file_id": None,
        "status": "unavailable",
        "library": "lightgbm",
        "lightgbm_version": lgb.__version__,
    }
    return {
        "message": message,
        "train_config": train_config,
        "trainConfig": train_config,
    }


def init_train_from_parent(node_item: NodeItem) -> dict:
    """On connection: expose train parquet metadata; model not trained yet."""
    if not node_item.parent:
        return _empty_response("No parent connected.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        return _empty_response("Run the parent node first.")

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    return _build_response_data(
        node_item,
        form_data,
        int(parquet_file_id),
        status="not_executed",
        message="Model not trained yet. Run the node to train LightGBM.",
    )


def run_train(form_data: dict) -> dict:
    """Load train parquet → fit LightGBM → persist model → response_data."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    train_parquet_id = _resolve_train_parquet_id(node_item, form_data)
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    if not task_type:
        return _build_response_data(
            node_item,
            form_data,
            train_parquet_id,
            status="not_executed",
            message="Select task type (classification or regression) and run training.",
        )

    train_df = _load_dataframe(train_parquet_id)

    valid_df = None
    if _truthy(_pick(form_data, "use_early_stopping", "useEarlyStopping")):
        valid_id = _resolve_validation_parquet_id(node_item)
        if valid_id is not None:
            valid_df = _load_dataframe(valid_id)

    model, extra = execute_train(
        train_df, form_data, node_item, valid_df=valid_df,
    )
    train_parquet_doc = _persist_parquet(node_item, train_df)
    model_doc = _persist_model(node_item, model)

    return _build_response_data(
        node_item,
        form_data,
        train_parquet_doc.id,
        model_doc=model_doc,
        extra=extra,
        status="complete",
    )


def train(form_data: dict) -> dict:
    """Dispatcher entry (original_id: train)."""
    try:
        return run_train(form_data)
    except Document.DoesNotExist:
        raise ValueError("Train or model document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
