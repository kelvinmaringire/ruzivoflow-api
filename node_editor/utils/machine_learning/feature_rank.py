"""
Feature Rank node — LightGBM feature importance chart and ranked table.

Uses booster.feature_importance() (same data as lightgbm.plot_importance):
  - gain: total gain of splits using the feature (recommended for quality)
  - split: number of times the feature is used in splits
  - cover: average coverage of splits using the feature
  - auto: split for native booster models (LightGBM default)

formData (snake_case; camelCase aliases accepted):
  - node_item_id
  - model_node_item_id / model_source_html_id — auto from connected Train or Evaluation
  - importance_type (auto|gain|split|cover), top_n, ignore_zero, precision

response_data:
  - feature_importance / featureImportance — ranked scores
  - plotly_figure — horizontal bar chart (Plotly)
  - rank_config / rankConfig, model_file_id, train_config pass-through
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
from plotly.io.json import to_json_plotly
from wagtail.documents.models import Document

from node_editor.models import Connection, NodeItem
from node_editor.utils.machine_learning.predict import _model_context_from_node

_IMPORTANCE_TYPES = frozenset({"auto", "gain", "split", "cover"})
_IMPORTANCE_LABELS = {
    "gain": "total gain of splits using the feature",
    "split": "number of times the feature is used to split",
    "cover": "average coverage of splits using the feature",
}
_MODEL_SOURCES = frozenset({"train", "evaluation", "evaluate"})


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


def _normalize_importance_type(raw) -> str:
    imp_type = str(raw or "gain").strip().lower()
    return imp_type if imp_type in _IMPORTANCE_TYPES else "gain"


def _resolve_importance_type(raw) -> str:
    """Map auto → split for native boosters (matches plot_importance behaviour)."""
    imp_type = _normalize_importance_type(raw)
    return "split" if imp_type == "auto" else imp_type


def _int_param(form_data: dict, *keys, default: int) -> int:
    raw = _pick(form_data, *keys, default=default)
    try:
        return int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be an integer.") from e


def _resolve_ignore_zero(form_data: dict) -> bool:
    if _pick(form_data, "ignore_zero", "ignoreZero") is not None:
        return _truthy(_pick(form_data, "ignore_zero", "ignoreZero", default=True))
    if _pick(form_data, "include_zero", "includeZero") is not None:
        return not _truthy(_pick(form_data, "include_zero", "includeZero"))
    return True


def _load_booster(model_file_id: int) -> lgb.Booster:
    if not Document.objects.filter(id=model_file_id).exists():
        raise ValueError(
            f"Model file {model_file_id} was not found. Re-run Train or Evaluation upstream."
        )
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        return lgb.Booster(model_str=f.read().decode("utf-8"))


def _node_original_id(node: NodeItem) -> str:
    return str(node.original_id or "").strip().lower()


def _connected_source_node(node_item: NodeItem) -> Optional[NodeItem]:
    conn = (
        Connection.objects.filter(
            workflow=node_item.workflow,
            targetId=node_item.html_id,
        )
        .order_by("id")
        .first()
    )
    if not conn:
        return None
    return NodeItem.objects.filter(
        workflow=node_item.workflow,
        html_id=conn.sourceId,
    ).first()


def _model_context_from_source_node(node: NodeItem) -> Dict[str, Any]:
    oid = _node_original_id(node)
    if oid not in _MODEL_SOURCES:
        raise ValueError("Connect Feature Rank to a Train or Evaluation node.")
    return _model_context_from_node(node)


def _find_model_context(node_item: NodeItem) -> Dict[str, Any]:
    source = _connected_source_node(node_item)
    if source is None:
        return {}
    try:
        return _model_context_from_source_node(source)
    except ValueError:
        return {}


def _resolve_model_context(node_item: NodeItem, form_data: dict) -> Dict[str, Any]:
    model_node_id = _pick(
        form_data,
        "model_node_item_id",
        "modelNodeItemId",
        "train_node_item_id",
        "trainNodeItemId",
    )
    if model_node_id is not None:
        try:
            model_node = NodeItem.objects.get(
                id=int(model_node_id),
                workflow_id=node_item.workflow_id,
            )
            return _model_context_from_source_node(model_node)
        except (NodeItem.DoesNotExist, ValueError):
            pass

    model_html = _pick(form_data, "model_source_html_id", "modelSourceHtmlId")
    if model_html:
        model_node = NodeItem.objects.filter(
            workflow=node_item.workflow,
            html_id=str(model_html),
        ).first()
        if model_node:
            try:
                return _model_context_from_source_node(model_node)
            except ValueError:
                pass

    source = _connected_source_node(node_item)
    if source is not None:
        return _model_context_from_source_node(source)

    raise ValueError("Connect Feature Rank to a Train or Evaluation node with a completed model.")


def _resolve_feature_names(booster: lgb.Booster, train_config: dict) -> List[str]:
    from_config = train_config.get("feature_names")
    if from_config:
        return [str(c) for c in from_config]

    booster_names = booster.feature_name()
    if booster_names:
        return [str(c) for c in booster_names]

    return [f"feature_{i}" for i in range(booster.num_feature())]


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


_VALID_CHART_THEMES = frozenset({
    "plotly_dark",
    "plotly",
    "plotly_white",
    "simple_white",
    "ggplot2",
    "seaborn",
    "presentation",
    "none",
})


def _resolve_chart_theme(form_data: Optional[dict]) -> str:
    raw = _pick(form_data or {}, "theme", "plotly_theme", "plotlyTheme", default="plotly_dark")
    theme = str(raw or "plotly_dark").strip()
    return theme if theme in _VALID_CHART_THEMES else "plotly_dark"


def _importance_bar_chart(
    ranked: List[Dict[str, Any]],
    importance_type: str,
    *,
    theme: str = "plotly_dark",
) -> dict:
    if not ranked:
        return {"data": [], "layout": {}}

    chart_df = pd.DataFrame(ranked).sort_values("importance", ascending=True)
    fig = px.bar(
        chart_df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Feature importance ({importance_type})",
        labels={
            "importance": f"Importance ({importance_type})",
            "feature": "Features",
        },
        hover_data={"rank": True, "importance_pct": ":.2f"},
        color_discrete_sequence=["#6366f1"],
    )
    fig.update_traces(marker_line_width=0, opacity=0.92)
    layout_kwargs: Dict[str, Any] = {
        "title": f"Feature importance ({importance_type})",
        "autosize": True,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": dict(l=12, r=24, t=48, b=12),
        "xaxis_title": f"Importance ({importance_type})",
        "yaxis_title": "",
        "hovermode": "closest",
    }
    if theme == "none":
        fig.update_layout(**layout_kwargs)
    else:
        fig.update_layout(template=theme, **layout_kwargs)
    return json.loads(to_json_plotly(fig))


def execute_feature_rank(form_data: dict, model_ctx: Dict[str, Any]) -> Dict[str, Any]:
    top_n = _int_param(form_data, "top_n", "topN", "max_features", "maxFeatures", default=25)
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    precision = _int_param(form_data, "precision", default=3)
    if precision < 0:
        raise ValueError("precision must be >= 0.")

    booster = _load_booster(model_ctx["model_file_id"])
    train_config = model_ctx.get("train_config") or {}
    feature_names = _resolve_feature_names(booster, train_config)
    importance_type = _resolve_importance_type(
        _pick(form_data, "importance_type", "importanceType"),
    )

    try:
        importances = np.asarray(
            booster.feature_importance(importance_type=importance_type),
            dtype=float,
        )
    except Exception as e:
        raise ValueError(f"Could not read feature importance ({importance_type}).") from e

    ignore_zero = _resolve_ignore_zero(form_data)
    ranked = _ranked_importance(
        feature_names,
        importances,
        top_n=top_n,
        ignore_zero=ignore_zero,
        precision=precision,
    )

    rank_config = {
        "importance_type": importance_type,
        "importance_description": _IMPORTANCE_LABELS.get(importance_type, importance_type),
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

    theme = _resolve_chart_theme(form_data)

    return {
        "rank_config": rank_config,
        "feature_importance": {
            "scores": ranked,
            "importance_type": importance_type,
            "status": "complete",
        },
        "plotly_figure": _importance_bar_chart(
            ranked,
            importance_type,
            theme=theme,
        ),
    }


def _pending_rank_config(form_data: dict, model_ctx: Optional[dict], *, status: str) -> Dict[str, Any]:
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
    *,
    model_ctx: Optional[dict] = None,
    payload: Optional[dict] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    rank_config = (payload or {}).get("rank_config") or _pending_rank_config(
        form_data, model_ctx, status=status,
    )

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
                result["feature_names"] = _json_safe(train_config["feature_names"])
            if train_config.get("task_type"):
                result["task_type"] = train_config["task_type"]

    if payload:
        if payload.get("feature_importance"):
            result["feature_importance"] = _json_safe(payload["feature_importance"])
            result["featureImportance"] = result["feature_importance"]
        if payload.get("plotly_figure") is not None:
            plotly_figure = _json_safe(payload["plotly_figure"])
            result["plotly_figure"] = plotly_figure
            result["figure"] = plotly_figure
        scores = (payload.get("feature_importance") or {}).get("scores") or []
        if scores:
            result["stats"] = {
                "rows": len(scores),
                "columns": len(scores[0]),
                "column_names": list(scores[0].keys()),
            }

    result["rank_config"] = _json_safe(rank_config)
    result["rankConfig"] = result["rank_config"]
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
        return _empty_response("Connect Feature Rank to a Train or Evaluation node.")

    return _build_response_data(
        form_data,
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
            model_ctx=model_ctx,
            status="not_executed",
            message="Upstream model is not ready. Run the training node first.",
        )

    payload = execute_feature_rank(form_data, model_ctx)
    return _build_response_data(
        form_data,
        model_ctx=model_ctx,
        payload=payload,
        status="complete",
    )


def feature_rank(form_data: dict) -> dict:
    """Dispatcher entry (original_id: feature_rank)."""
    try:
        return run_feature_rank(form_data)
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        return _empty_response(f"NodeItem with id {nid} does not exist.")
    except ValueError as e:
        return _empty_response(str(e))
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
