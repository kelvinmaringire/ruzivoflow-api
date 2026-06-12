"""
Pie chart node: builds Plotly JSON for PieChart.vue (Plotly.react).

PUT .../node_item/form_data/<id>/ with labels_column, values_column, theme, hole,
textinfo, textposition, insidetextorientation, hoverinfo, automargin, and input_data.
Loads upstream data via _load_input_dataframe (parent parquet preferred).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
from plotly.io.json import to_json_plotly

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.python_code import _load_input_dataframe

logger = logging.getLogger(__name__)

PIE_CHART_DEBUG = os.getenv("PIE_CHART_DEBUG", "0") == "1"

VALID_THEMES = frozenset({
    "plotly_dark",
    "plotly",
    "plotly_white",
    "simple_white",
    "ggplot2",
    "seaborn",
    "presentation",
    "none",
})

VALID_TEXT_POSITIONS = frozenset({"inside", "outside", "auto", "none"})

VALID_TEXT_INFO = frozenset({
    "label",
    "text",
    "value",
    "percent",
    "label+percent",
    "label+value",
    "label+text",
    "label+value+percent",
    "label+percent+value",
    "label+percent+text",
    "percent+label",
    "value+label",
    "value+percent",
    "none",
})

VALID_INSIDETEXT_ORIENTATIONS = frozenset({"auto", "horizontal", "radial", "tangential"})

VALID_HOVER_INFO = frozenset({
    "label+percent",
    "label+percent+name",
    "label+value",
    "all",
    "none",
    "skip",
})

DEFAULT_THEME = "plotly_dark"
DEFAULT_TEXT_POSITION = "auto"
DEFAULT_TEXT_INFO = "label+percent"
DEFAULT_INSIDETEXT_ORIENTATION = "auto"
DEFAULT_HOVER_INFO = "label+percent"


def _log_step(step: str, *, level: int = logging.INFO, **extra: Any) -> None:
    """Emit a single-line milestone to the container terminal (docker compose logs)."""
    if level == logging.DEBUG and not PIE_CHART_DEBUG:
        return
    parts = ["[PIE_CHART]", step]
    if extra:
        parts.append(" ".join(f"{k}={v}" for k, v in extra.items()))
    msg = " | ".join(parts)
    logger.log(level, msg)
    if level >= logging.INFO:
        print(msg, flush=True)


def _summarize_form_data(form_data: dict) -> dict:
    """Safe summary for logs (no html_table body)."""
    input_data = form_data.get("input_data") or {}
    stats = input_data.get("stats") or {}
    return {
        "node_item_id": _pick(form_data, "node_item_id", "nodeItemId"),
        "labels_column": _resolve_labels_column(form_data),
        "values_column": _resolve_values_column(form_data),
        "theme": _resolve_theme(form_data),
        "hole": _resolve_hole(form_data),
        "textposition": _resolve_textposition(form_data),
        "textinfo": _resolve_textinfo(form_data),
        "insidetextorientation": _resolve_insidetextorientation(form_data),
        "hoverinfo": _resolve_hoverinfo(form_data),
        "automargin": _resolve_automargin(form_data),
        "input_data_keys": sorted(input_data.keys()) if isinstance(input_data, dict) else [],
        "input_parquet_file_id": input_data.get("parquet_file_id"),
        "input_rows": stats.get("rows"),
        "input_columns": stats.get("columns"),
        "input_column_count": len(stats.get("column_names") or []),
        "has_html_table": bool(input_data.get("html_table")),
    }


def _summarize_response(result: dict) -> dict:
    fig = result.get("plotly_figure")
    trace_count = len(fig.get("data", [])) if isinstance(fig, dict) else 0
    return {
        "has_plotly_figure": fig is not None and trace_count > 0,
        "trace_count": trace_count,
        "message": result.get("message") or result.get("error"),
        "stats_rows": (result.get("stats") or {}).get("rows"),
        "labels_column": result.get("labels_column"),
        "values_column": result.get("values_column"),
        "hoverinfo": result.get("hoverinfo"),
        "automargin": result.get("automargin"),
    }


def _pick(form_data: dict, *keys: str, default=None):
    for key in keys:
        if key in form_data and form_data[key] is not None:
            return form_data[key]
    return default


def _empty_stats() -> dict:
    return {"rows": 0, "columns": 0, "column_names": []}


def _soft_error(message: str, *, stats: Optional[dict] = None, **extra: Any) -> dict:
    out: dict = {
        "message": message,
        "plotly_figure": None,
        "figure": None,
        "stats": stats if stats is not None else _empty_stats(),
    }
    out.update(extra)
    return out


def _stats_from_df(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
    }


def _resolve_theme(form_data: dict) -> str:
    raw = _pick(form_data, "theme", "plotly_theme", "plotlyTheme", default=DEFAULT_THEME)
    if not isinstance(raw, str):
        return DEFAULT_THEME
    theme = raw.strip()
    if theme in VALID_THEMES:
        return theme
    return DEFAULT_THEME


def _resolve_labels_column(form_data: dict) -> Optional[str]:
    raw = _pick(
        form_data,
        "labels_column",
        "labelsColumn",
        "x_column",
        "xColumn",
        "names_column",
        "namesColumn",
        "label_column",
        "labelColumn",
        "name_column",
        "nameColumn",
    )
    if raw is None:
        return None
    col = str(raw).strip()
    return col or None


def _resolve_values_column(form_data: dict) -> Optional[str]:
    raw = _pick(
        form_data,
        "values_column",
        "valuesColumn",
        "y_column",
        "yColumn",
        "value_column",
        "valueColumn",
    )
    if raw is None:
        return None
    col = str(raw).strip()
    return col or None


def _resolve_hole(form_data: dict) -> float:
    raw = _pick(form_data, "hole", "donut_hole", "donutHole", default=0)
    try:
        hole = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(0.95, hole))


def _resolve_textposition(form_data: dict) -> str:
    raw = _pick(form_data, "textposition", "text_position", "textPosition", default=DEFAULT_TEXT_POSITION)
    if not isinstance(raw, str):
        return DEFAULT_TEXT_POSITION
    pos = raw.strip().lower()
    if pos in VALID_TEXT_POSITIONS:
        return pos
    return DEFAULT_TEXT_POSITION


def _resolve_textinfo(form_data: dict) -> str:
    raw = _pick(form_data, "textinfo", "text_info", "textInfo", default=DEFAULT_TEXT_INFO)
    if not isinstance(raw, str):
        return DEFAULT_TEXT_INFO
    info = raw.strip().lower()
    if info in VALID_TEXT_INFO:
        return info
    return DEFAULT_TEXT_INFO


def _resolve_insidetextorientation(form_data: dict) -> str:
    raw = _pick(
        form_data,
        "insidetextorientation",
        "inside_text_orientation",
        "insideTextOrientation",
        default=DEFAULT_INSIDETEXT_ORIENTATION,
    )
    if not isinstance(raw, str):
        return DEFAULT_INSIDETEXT_ORIENTATION
    orient = raw.strip().lower()
    if orient in VALID_INSIDETEXT_ORIENTATIONS:
        return orient
    return DEFAULT_INSIDETEXT_ORIENTATION


def _resolve_hoverinfo(form_data: dict) -> str:
    raw = _pick(form_data, "hoverinfo", "hover_info", "hoverInfo", default=DEFAULT_HOVER_INFO)
    if not isinstance(raw, str):
        return DEFAULT_HOVER_INFO
    info = raw.strip().lower()
    if info in VALID_HOVER_INFO:
        return info
    return DEFAULT_HOVER_INFO


def _resolve_automargin(form_data: dict) -> bool:
    raw = _pick(form_data, "automargin", "auto_margin", "autoMargin", default=False)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _figure_to_plotly_dict(fig) -> dict:
    """JSON-safe {data, layout} for plotly.js."""
    return json.loads(to_json_plotly(fig))


def init_pie_chart_from_parent(node_item: NodeItem) -> dict:
    """On connection: mirror parent stats and parquet id for _load_input_dataframe."""
    _log_step(
        "init_from_parent start",
        node_item_id=node_item.id,
        html_id=node_item.html_id,
        parent_id=node_item.parent_id,
    )
    if not node_item.parent:
        return {
            "stats": _empty_stats(),
            "plotly_figure": None,
            "message": "No parent connected.",
        }

    parent_response = node_item.parent.response_data or {}
    parent_stats = parent_response.get("stats") or {}
    column_names = parent_stats.get("column_names") or []
    parquet_file_id = parent_response.get("parquet_file_id")

    if not column_names and parquet_file_id is None:
        return {
            "stats": _empty_stats(),
            "plotly_figure": None,
            "message": "Run the parent node first.",
        }

    out: dict = {
        "stats": {
            "rows": parent_stats.get("rows", 0),
            "columns": parent_stats.get("columns", len(column_names)),
            "column_names": list(column_names),
        },
        "plotly_figure": None,
        "message": None,
    }
    if parquet_file_id is not None:
        out["parquet_file_id"] = parquet_file_id
    _log_step(
        "init_from_parent done",
        node_item_id=node_item.id,
        columns=len(out.get("stats", {}).get("column_names") or []),
        parquet_file_id=out.get("parquet_file_id"),
        message=out.get("message"),
    )
    return out


def pie_chart(form_data: dict) -> dict:
    """
    Build response_data for the Pie Chart panel (Generate chart).
    Soft validation failures return message + plotly_figure: null (no HTTP 4xx).
    """
    t0 = time.monotonic()

    def _finish(result: dict, step: str) -> dict:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        summary = _summarize_response(result)
        _log_step(
            f"pie_chart done ({step})",
            elapsed_ms=elapsed_ms,
            **summary,
        )
        if PIE_CHART_DEBUG:
            try:
                payload_bytes = len(json.dumps(result, default=str))
            except Exception as enc_err:
                payload_bytes = -1
                _log_step(
                    "response_json_size failed",
                    level=logging.WARNING,
                    error=str(enc_err),
                )
            else:
                _log_step(
                    "response_json_size",
                    level=logging.DEBUG,
                    bytes=payload_bytes,
                )
        return result

    _log_step("pie_chart start", **_summarize_form_data(form_data))

    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        _log_step("pie_chart fail", reason="missing node_item_id")
        raise ValueError("node_item_id is required.")

    try:
        node_item = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist:
        _log_step("pie_chart fail", reason="node not found", node_item_id=node_item_id)
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.") from None

    _log_step(
        "node_item loaded",
        node_item_id=node_item_id,
        html_id=node_item.html_id,
        parent_id=node_item.parent_id,
        parent_parquet=(node_item.parent.response_data or {}).get("parquet_file_id")
        if node_item.parent
        else None,
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )

    labels_col = _resolve_labels_column(form_data)
    values_col = _resolve_values_column(form_data)
    theme = _resolve_theme(form_data)
    hole = _resolve_hole(form_data)
    textposition = _resolve_textposition(form_data)
    textinfo = _resolve_textinfo(form_data)
    insidetextorientation = _resolve_insidetextorientation(form_data)
    hoverinfo = _resolve_hoverinfo(form_data)
    automargin = _resolve_automargin(form_data)

    if not labels_col:
        return _finish(_soft_error("labels_column and values_column are required."), "validation")
    if not values_col:
        return _finish(_soft_error("labels_column and values_column are required."), "validation")
    if labels_col == values_col:
        return _finish(
            _soft_error("Labels and values columns must be different."),
            "validation",
        )

    _log_step("load_input_dataframe start", elapsed_ms=int((time.monotonic() - t0) * 1000))
    t_load = time.monotonic()
    try:
        df, err = _load_input_dataframe(form_data)
    except Exception:
        logger.exception("[PIE_CHART] | load_input_dataframe raised")
        raise
    load_ms = int((time.monotonic() - t_load) * 1000)
    _log_step(
        "load_input_dataframe done",
        elapsed_ms=int((time.monotonic() - t0) * 1000),
        load_ms=load_ms,
        ok=err is None and df is not None,
        error=err.get("error") if err else None,
    )

    if err is not None:
        msg = err.get("message") or err.get("error") or "Failed to load input data."
        return _finish(
            _soft_error(msg, error=err.get("error")),
            "load_error",
        )

    if df is None:
        return _finish(_soft_error("Failed to load input data."), "load_empty")

    upstream_stats = (form_data.get("input_data") or {}).get("stats")
    full_stats = _stats_from_df(df)
    _log_step(
        "dataframe ready",
        rows=full_stats["rows"],
        columns=full_stats["columns"],
        labels_column=labels_col,
        values_column=values_col,
        theme=theme,
        hole=hole,
        textposition=textposition,
        textinfo=textinfo,
        insidetextorientation=insidetextorientation,
        hoverinfo=hoverinfo,
        automargin=automargin,
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )

    if labels_col not in df.columns:
        return _finish(
            _soft_error(
                f'Column not found in data: "{labels_col}"',
                stats=full_stats,
                labels_column=labels_col,
                values_column=values_col,
                theme=theme,
            ),
            "missing_labels_column",
        )
    if values_col not in df.columns:
        return _finish(
            _soft_error(
                f'Column not found in data: "{values_col}"',
                stats=full_stats,
                labels_column=labels_col,
                values_column=values_col,
                theme=theme,
            ),
            "missing_values_column",
        )

    plot_df = df[[labels_col, values_col]].dropna(subset=[labels_col, values_col]).copy()
    if plot_df.empty:
        return _finish(
            _soft_error(
                "No rows remain after removing null values in the labels and values columns.",
                stats=full_stats,
                labels_column=labels_col,
                values_column=values_col,
                theme=theme,
            ),
            "empty_after_dropna",
        )

    numeric_values = pd.to_numeric(plot_df[values_col], errors="coerce")
    if numeric_values.isna().all():
        return _finish(
            _soft_error(
                f'Values column "{values_col}" must contain numeric data.',
                stats=full_stats,
                labels_column=labels_col,
                values_column=values_col,
                theme=theme,
            ),
            "non_numeric_values",
        )

    plot_df[values_col] = numeric_values
    plot_df = plot_df.loc[plot_df[values_col].notna()]
    if plot_df.empty:
        return _finish(
            _soft_error(
                "No rows remain after converting values to numeric.",
                stats=full_stats,
                labels_column=labels_col,
                values_column=values_col,
                theme=theme,
            ),
            "empty_after_numeric",
        )

    if (plot_df[values_col] < 0).any():
        return _finish(
            _soft_error(
                "Pie chart values must be zero or positive.",
                stats=full_stats,
                labels_column=labels_col,
                values_column=values_col,
                theme=theme,
            ),
            "negative_values",
        )

    if plot_df[values_col].sum() <= 0:
        return _finish(
            _soft_error(
                "Pie chart values must sum to a positive total.",
                stats=full_stats,
                labels_column=labels_col,
                values_column=values_col,
                theme=theme,
            ),
            "zero_total",
        )

    _log_step(
        "plotly build start",
        plot_rows=len(plot_df),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )
    t_plot = time.monotonic()
    try:
        fig = px.pie(
            plot_df,
            names=labels_col,
            values=values_col,
            title=f"{values_col} by {labels_col}",
        )
        fig.update_traces(
            hole=hole,
            textposition=textposition,
            textinfo=textinfo,
            insidetextorientation=insidetextorientation,
            hoverinfo=hoverinfo,
            automargin=automargin,
        )
        layout_kwargs: dict = {
            "autosize": True,
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
        }
        if theme == "none":
            fig.update_layout(**layout_kwargs)
        else:
            fig.update_layout(template=theme, **layout_kwargs)

        plotly_figure = _figure_to_plotly_dict(fig)
    except Exception:
        logger.exception("[PIE_CHART] | plotly build raised")
        raise

    plot_ms = int((time.monotonic() - t_plot) * 1000)
    _log_step(
        "plotly build done",
        plot_ms=plot_ms,
        trace_count=len(plotly_figure.get("data", [])),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )

    result: Dict[str, Any] = {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "stats": full_stats,
        "labels_column": labels_col,
        "values_column": values_col,
        "x_column": labels_col,
        "y_column": values_col,
        "theme": theme,
        "hole": hole,
        "textposition": textposition,
        "textinfo": textinfo,
        "insidetextorientation": insidetextorientation,
        "hoverinfo": hoverinfo,
        "automargin": automargin,
    }
    if upstream_stats:
        result["upstream_stats"] = upstream_stats
    return _finish(result, "success")
