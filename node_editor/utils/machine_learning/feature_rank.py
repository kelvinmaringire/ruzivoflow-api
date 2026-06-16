"""
Feature Rank node — LightGBM feature importance chart and ranked table.

Uses booster.feature_importance() (same data as lightgbm.plot_importance):
  - gain: total gain of splits using the feature (recommended for quality)
  - split: number of times the feature is used in splits
  - cover: average coverage of splits using the feature
  - auto: split for native booster models (LightGBM default)

References:
  https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.plot_importance.html

formData (snake_case; camelCase aliases accepted):
  - node_item_id, model_node_item_id, model_file_id
  - importance_type (auto|gain|split|cover), top_n, ignore_zero, precision

response_data:
  - feature_importance / featureImportance — ranked scores
  - plotly_figure — horizontal bar chart (Plotly)
  - table_figure — ranked importance table
  - model_file_id, train_config pass-through
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_IMPORTANCE_TYPES = frozenset({"auto", "gain", "split", "cover"})
_IMPORTANCE_LABELS = {
    "gain": "total gain of splits using the feature",
    "split": "number of times the feature is used to split",
    "cover": "average coverage of splits using the feature",
}
_MODEL_SOURCES = frozenset({"train", "hyper_tuning", "hyperparameter_tuning", "load_model"})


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


def _normalize_importance_type(raw) -> str:
    imp_type = str(raw or "gain").strip().lower()
    return imp_type if imp_type in _IMPORTANCE_TYPES else "gain"


def _resolve_importance_type(raw, booster: lgb.Booster) -> str:
    """Map auto → split for native boosters (matches plot_importance behaviour)."""
    imp_type = _normalize_importance_type(raw)
    if imp_type != "auto":
        return imp_type
    return "split"


def _int_param(form_data: dict, *keys, default: int) -> int:
    raw = _pick(form_data, *keys, default=default)
    try:
        return int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be an integer.") from e


def _load_booster(model_file_id: int) -> lgb.Booster:
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        model_str = f.read().decode("utf-8")
    return lgb.Booster(model_str=model_str)


def _node_response(node_item_id: int, workflow_id: int) -> dict:
    node = NodeItem.objects.get(id=node_item_id)
    if node.workflow_id != workflow_id:
        raise ValueError(f"NodeItem {node_item_id} is not in the same workflow.")
    return node.response_data or {}


def _find_model_context(node_item: NodeItem) -> Dict[str, Any]:
    fallback: Optional[Dict[str, Any]] = None
    nodes: List[NodeItem] = []
    if node_item.parent:
        nodes.append(node_item.parent)
    nodes.extend(node_item.get_ancestors())

    for node in nodes:
        response = node.response_data or {}
        model_file_id = response.get("model_file_id")
        train_config = response.get("train_config") or response.get("trainConfig") or {}
        if model_file_id is None:
            continue
        if train_config.get("status") not in (None, "complete"):
            continue
        ctx = {
            "model_file_id": int(model_file_id),
            "train_config": train_config,
            "source_node_id": node.id,
            "source_original_id": node.original_id,
        }
        if node.original_id in _MODEL_SOURCES:
            return ctx
        if fallback is None:
            fallback = ctx
    return fallback or {}


def _resolve_model_context(node_item: NodeItem, form_data: dict) -> Dict[str, Any]:
    model_node_id = _pick(
        form_data,
        "model_node_item_id",
        "modelNodeItemId",
        "train_node_item_id",
        "trainNodeItemId",
    )
    if model_node_id is not None:
        response = _node_response(int(model_node_id), node_item.workflow_id)
        train_config = response.get("train_config") or response.get("trainConfig") or {}
        model_file_id = response.get("model_file_id") or _pick(form_data, "model_file_id", "modelFileId")
        if model_file_id is None:
            raise ValueError("Selected model node has no saved model.")
        return {
            "model_file_id": int(model_file_id),
            "train_config": train_config,
            "source_node_id": int(model_node_id),
            "source_original_id": None,
        }

    explicit = _pick(form_data, "model_file_id", "modelFileId")
    if explicit is not None:
        ctx = _find_model_context(node_item)
        train_config = _pick(form_data, "train_config", "trainConfig") or ctx.get("train_config", {})
        return {
            "model_file_id": int(explicit),
            "train_config": train_config,
            "source_node_id": ctx.get("source_node_id"),
            "source_original_id": ctx.get("source_original_id"),
        }

    ctx = _find_model_context(node_item)
    if not ctx:
        raise ValueError(
            "No trained model found. Connect to Train / Hyperparameter Tuning / Load Model "
            "or set model_node_item_id."
        )
    return ctx


def _resolve_feature_names(
    booster: lgb.Booster,
    train_config: dict,
) -> List[str]:
    from_config = train_config.get("feature_names")
    if from_config:
        return [str(c) for c in from_config]

    booster_names = booster.feature_name()
    if booster_names:
        return [str(c) for c in booster_names]

    n_features = booster.num_feature()
    return [f"feature_{i}" for i in range(n_features)]


def _ranked_importance(
    feature_names: List[str],
    importances: np.ndarray,
    *,
    top_n: int,
    ignore_zero: bool,
    precision: int,
) -> List[Dict[str, Any]]:
    if len(feature_names) != len(importances):
        n = min(len(feature_names), len(importances))
        feature_names = feature_names[:n]
        importances = importances[:n]

    pairs = list(zip(feature_names, importances))
    if ignore_zero:
        pairs = [(name, score) for name, score in pairs if float(score) != 0.0]

    total = float(np.sum([float(s) for _, s in pairs]))
    pairs.sort(key=lambda item: float(item[1]), reverse=True)

    ranked: List[Dict[str, Any]] = []
    for rank, (feature, score) in enumerate(pairs[:top_n], start=1):
        score_f = round(float(score), precision)
        pct = (float(score) / total * 100.0) if total > 0 else 0.0
        ranked.append({
            "rank": rank,
            "feature": str(feature),
            "importance": _json_safe(score_f),
            "importance_pct": _json_safe(round(pct, precision)),
        })
    return ranked


def _importance_type_label(importance_type: str) -> str:
    return _IMPORTANCE_LABELS.get(importance_type, importance_type)


def _importance_bar_chart(
    ranked: List[Dict[str, Any]],
    importance_type: str,
) -> dict:
    if not ranked:
        return {"data": [], "layout": {}}

    chart_df = pd.DataFrame(ranked).sort_values("importance", ascending=True)
    fig = px.bar(
        chart_df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"LightGBM feature importance ({importance_type})",
        labels={
            "importance": f"Feature importance ({importance_type})",
            "feature": "Features",
        },
        hover_data={"rank": True, "importance_pct": ":.2f"},
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40, b=8),
        height=max(320, 28 * len(chart_df)),
        xaxis_title=f"Feature importance ({importance_type})",
        yaxis_title="Features",
    )
    return fig.to_plotly_json()


def execute_feature_rank(
    form_data: dict,
    model_ctx: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], dict, Dict[str, Any]]:
    top_n = _int_param(form_data, "top_n", "topN", "max_features", "maxFeatures", default=25)
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if _pick(form_data, "ignore_zero", "ignoreZero") is not None:
        ignore_zero = _truthy(_pick(form_data, "ignore_zero", "ignoreZero", default=True))
    elif _pick(form_data, "include_zero", "includeZero") is not None:
        ignore_zero = not _truthy(_pick(form_data, "include_zero", "includeZero"))
    else:
        ignore_zero = True

    precision = _int_param(form_data, "precision", default=3)
    if precision < 0:
        raise ValueError("precision must be >= 0.")

    booster = _load_booster(model_ctx["model_file_id"])
    train_config = model_ctx.get("train_config") or {}
    feature_names = _resolve_feature_names(booster, train_config)
    importance_type = _resolve_importance_type(
        _pick(form_data, "importance_type", "importanceType"),
        booster,
    )

    try:
        importances = np.asarray(
            booster.feature_importance(importance_type=importance_type),
            dtype=float,
        )
    except Exception as e:
        raise ValueError(f"Could not read feature importance ({importance_type}).") from e

    ranked = _ranked_importance(
        feature_names,
        importances,
        top_n=top_n,
        ignore_zero=ignore_zero,
        precision=precision,
    )
    bar_chart = _importance_bar_chart(ranked, importance_type)

    rank_config = {
        "importance_type": importance_type,
        "importance_description": _importance_type_label(importance_type),
        "top_n": top_n,
        "ignore_zero": ignore_zero,
        "precision": precision,
        "n_features": len(feature_names),
        "n_features_shown": len(ranked),
        "model_file_id": model_ctx["model_file_id"],
        "status": "complete",
        "library": "lightgbm",
        "lightgbm_version": lgb.__version__,
    }
    if model_ctx.get("source_node_id"):
        rank_config["model_node_item_id"] = model_ctx["source_node_id"]

    feature_importance = {
        "scores": ranked,
        "importance_type": importance_type,
        "status": "complete",
    }
    return ranked, bar_chart, {"rank_config": rank_config, "feature_importance": feature_importance}


def _rank_config_from_form(
    form_data: dict,
    model_ctx: Optional[dict],
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    train_config = (model_ctx or {}).get("train_config") or {}
    return {
        "importance_type": _normalize_importance_type(
            _pick(form_data, "importance_type", "importanceType"),
        ),
        "top_n": _pick(form_data, "top_n", "topN", default=25),
        "model_file_id": (model_ctx or {}).get("model_file_id"),
        "task_type": train_config.get("task_type"),
        "target_column": train_config.get("target_column"),
        "status": status,
        "library": "lightgbm",
    }


def _build_response_data(
    form_data: dict,
    node_item: NodeItem,
    *,
    model_ctx: Optional[dict] = None,
    ranked: Optional[List[Dict[str, Any]]] = None,
    bar_chart: Optional[dict] = None,
    extra: Optional[dict] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    rank_config = _rank_config_from_form(form_data, model_ctx, status=status)

    result: Dict[str, Any] = {}
    if message:
        result["message"] = message

    if model_ctx:
        result["model_file_id"] = model_ctx["model_file_id"]
        train_config = model_ctx.get("train_config") or {}
        if train_config:
            result["train_config"] = _json_safe(train_config)
            result["trainConfig"] = result["train_config"]
            if train_config.get("feature_names"):
                result["feature_names"] = train_config["feature_names"]
            if train_config.get("task_type"):
                result["task_type"] = train_config["task_type"]

    if extra:
        if extra.get("rank_config"):
            rank_config.update(extra["rank_config"])
        if extra.get("feature_importance"):
            result["feature_importance"] = _json_safe(extra["feature_importance"])
            result["featureImportance"] = result["feature_importance"]

    result["rank_config"] = _json_safe(rank_config)
    result["rankConfig"] = result["rank_config"]

    if ranked is not None:
        table_df = pd.DataFrame(ranked)
        table_figure = dataframe_to_plotly_table(table_df, max_rows=preview_max_rows)
        result["table_figure"] = table_figure
        result["tableFigure"] = table_figure
        result["stats"] = {
            "rows": len(ranked),
            "columns": len(table_df.columns),
            "column_names": list(table_df.columns),
        }
        result["preview_max_rows"] = preview_max_rows
        result["max_rows"] = preview_max_rows

    if bar_chart is not None:
        result["plotly_figure"] = bar_chart
        result["figure"] = bar_chart

    return result


def _empty_response(message: str) -> dict:
    rank_config = {
        "importance_type": "gain",
        "top_n": 25,
        "status": "unavailable",
    }
    return {
        "message": message,
        "rank_config": rank_config,
        "rankConfig": rank_config,
        "feature_importance": {"scores": [], "status": "unavailable"},
        "featureImportance": {"scores": [], "status": "unavailable"},
    }


def init_feature_rank_from_parent(node_item: NodeItem) -> dict:
    """On connection: preview model context; importances not computed yet."""
    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    model_ctx = _find_model_context(node_item)
    if not model_ctx:
        return _empty_response(
            "Connect to a trained model node (Train, Hyperparameter Tuning, or Load Model)."
        )

    return _build_response_data(
        form_data,
        node_item,
        model_ctx=model_ctx,
        status="not_executed",
        message="Feature importance not computed yet. Run the node to generate the chart.",
    )


def run_feature_rank(form_data: dict) -> dict:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    model_ctx = _resolve_model_context(node_item, form_data)
    train_config = model_ctx.get("train_config") or {}
    if train_config.get("status") not in (None, "complete"):
        return _build_response_data(
            form_data,
            node_item,
            model_ctx=model_ctx,
            status="not_executed",
            message="Upstream model is not ready. Run the training node first.",
        )

    ranked, bar_chart, extra = execute_feature_rank(form_data, model_ctx)
    return _build_response_data(
        form_data,
        node_item,
        model_ctx=model_ctx,
        ranked=ranked,
        bar_chart=bar_chart,
        extra=extra,
        status="complete",
    )


def feature_rank(form_data: dict) -> dict:
    """Dispatcher entry (original_id: feature_rank)."""
    try:
        return run_feature_rank(form_data)
    except Document.DoesNotExist:
        raise ValueError("Model document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
