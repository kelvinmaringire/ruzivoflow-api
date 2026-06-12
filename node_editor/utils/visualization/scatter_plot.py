"""
Scatter plot node: builds Plotly JSON for ScatterPlot.vue (Plotly.react).

PUT .../node_item/form_data/<id>/ with x_column, y_column, theme, mode, marker_size,
and optional color_column, text_column, text_position, group_column, scatter_gap,
and input_data.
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

SCATTER_PLOT_DEBUG = os.getenv("SCATTER_PLOT_DEBUG", "0") == "1"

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

VALID_MODES = frozenset({"markers", "lines", "lines+markers", "markers+text"})

VALID_TEXT_POSITIONS = frozenset({
    "top center",
    "bottom center",
    "middle center",
    "top left",
    "top right",
    "bottom left",
    "bottom right",
})

DEFAULT_THEME = "plotly_dark"
DEFAULT_MODE = "markers"
DEFAULT_MARKER_SIZE = 12
MIN_MARKER_SIZE = 1
MAX_MARKER_SIZE = 64
DEFAULT_TEXT_POSITION = "top center"
DEFAULT_LINE_SHAPE = "linear"
DEFAULT_LINE_DASH = "solid"


def _log_step(step: str, *, level: int = logging.INFO, **extra: Any) -> None:
    """Emit a single-line milestone to the container terminal (docker compose logs)."""
    if level == logging.DEBUG and not SCATTER_PLOT_DEBUG:
        return
    parts = ["[SCATTER_PLOT]", step]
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
        "x_column": _pick(form_data, "x_column", "xColumn"),
        "y_column": _pick(form_data, "y_column", "yColumn"),
        "color_column": _pick(form_data, "color_column", "colorColumn"),
        "text_column": _pick(form_data, "text_column", "textColumn"),
        "group_column": _pick(form_data, "group_column", "groupColumn"),
        "theme": _resolve_theme(form_data),
        "mode": _resolve_mode(form_data),
        "marker_size": _resolve_marker_size(form_data),
        "text_position": _resolve_text_position(form_data),
        "scatter_gap": _resolve_scatter_gap(form_data),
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
        "x_column": result.get("x_column"),
        "y_column": result.get("y_column"),
        "mode": result.get("mode"),
        "marker_size": result.get("marker_size"),
        "color_column": result.get("color_column"),
        "text_column": result.get("text_column"),
        "group_column": result.get("group_column"),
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


def _resolve_mode(form_data: dict) -> str:
    raw = _pick(form_data, "mode", "scatter_mode", "scatterMode")
    if isinstance(raw, str):
        mode = raw.strip()
        if mode in VALID_MODES:
            return mode
    return DEFAULT_MODE


def _resolve_marker_size(form_data: dict) -> float:
    raw = _pick(form_data, "marker_size", "markerSize", default=DEFAULT_MARKER_SIZE)
    try:
        size = float(raw)
    except (TypeError, ValueError):
        return float(DEFAULT_MARKER_SIZE)
    if size < MIN_MARKER_SIZE:
        return float(MIN_MARKER_SIZE)
    if size > MAX_MARKER_SIZE:
        return float(MAX_MARKER_SIZE)
    return size


def _resolve_text_position(form_data: dict) -> str:
    raw = _pick(form_data, "text_position", "textPosition", default=DEFAULT_TEXT_POSITION)
    if not isinstance(raw, str):
        return DEFAULT_TEXT_POSITION
    pos = raw.strip()
    if pos in VALID_TEXT_POSITIONS:
        return pos
    return DEFAULT_TEXT_POSITION


def _resolve_scatter_gap(form_data: dict) -> Optional[float]:
    raw = _pick(form_data, "scatter_gap", "scatterGap")
    if raw is None or raw == "":
        return None
    try:
        gap = float(raw)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(2.0, gap))


def _optional_column(form_data: dict, *keys: str) -> Optional[str]:
    raw = _pick(form_data, *keys)
    if raw is None:
        return None
    col = str(raw).strip()
    return col or None


def _figure_to_plotly_dict(fig) -> dict:
    """JSON-safe {data, layout} for plotly.js."""
    return json.loads(to_json_plotly(fig))


def init_scatter_plot_from_parent(node_item: NodeItem) -> dict:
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


def scatter_plot(form_data: dict) -> dict:
    """
    Build response_data for the Scatter Plot panel (Generate chart).
    Soft validation failures return message + plotly_figure: null (no HTTP 4xx).
    """
    t0 = time.monotonic()

    def _finish(result: dict, step: str) -> dict:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        summary = _summarize_response(result)
        _log_step(
            f"scatter_plot done ({step})",
            elapsed_ms=elapsed_ms,
            **summary,
        )
        if SCATTER_PLOT_DEBUG:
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

    _log_step("scatter_plot start", **_summarize_form_data(form_data))

    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        _log_step("scatter_plot fail", reason="missing node_item_id")
        raise ValueError("node_item_id is required.")

    try:
        node_item = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist:
        _log_step("scatter_plot fail", reason="node not found", node_item_id=node_item_id)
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

    x_col = _pick(form_data, "x_column", "xColumn")
    y_col = _pick(form_data, "y_column", "yColumn")
    color_col = _optional_column(form_data, "color_column", "colorColumn")
    text_col = _optional_column(form_data, "text_column", "textColumn")
    group_col = _optional_column(form_data, "group_column", "groupColumn")
    theme = _resolve_theme(form_data)
    mode = _resolve_mode(form_data)
    marker_size = _resolve_marker_size(form_data)
    text_position = _resolve_text_position(form_data)
    scatter_gap = _resolve_scatter_gap(form_data)

    if not x_col or not str(x_col).strip():
        return _finish(_soft_error("x_column and y_column are required."), "validation")
    if not y_col or not str(y_col).strip():
        return _finish(_soft_error("x_column and y_column are required."), "validation")

    x_col = str(x_col).strip()
    y_col = str(y_col).strip()

    if x_col == y_col:
        return _finish(_soft_error("X and Y columns must be different."), "validation")

    if mode == "markers+text" and not text_col:
        return _finish(
            _soft_error("text_column is required when mode is markers+text."),
            "validation",
        )

    axis_cols = {x_col, y_col}
    optional_cols = {
        "color": color_col,
        "text": text_col,
        "group": group_col,
    }
    seen_optional: set[str] = set()
    for label, col in optional_cols.items():
        if not col:
            continue
        if col in axis_cols:
            return _finish(
                _soft_error(f"{label.title()} column must differ from X and Y columns."),
                "validation",
            )
        if col in seen_optional:
            return _finish(
                _soft_error("Optional columns must be distinct from one another."),
                "validation",
            )
        seen_optional.add(col)

    _log_step("load_input_dataframe start", elapsed_ms=int((time.monotonic() - t0) * 1000))
    t_load = time.monotonic()
    try:
        df, err = _load_input_dataframe(form_data)
    except Exception:
        logger.exception("[SCATTER_PLOT] | load_input_dataframe raised")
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
        x_column=x_col,
        y_column=y_col,
        color_column=color_col,
        text_column=text_col,
        group_column=group_col,
        theme=theme,
        mode=mode,
        marker_size=marker_size,
        text_position=text_position,
        scatter_gap=scatter_gap,
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )

    if x_col not in df.columns:
        return _finish(
            _soft_error(
                f'Column not found in data: "{x_col}"',
                stats=full_stats,
                x_column=x_col,
                y_column=y_col,
                theme=theme,
            ),
            "missing_x_column",
        )
    if y_col not in df.columns:
        return _finish(
            _soft_error(
                f'Column not found in data: "{y_col}"',
                stats=full_stats,
                x_column=x_col,
                y_column=y_col,
                theme=theme,
            ),
            "missing_y_column",
        )

    for label, col in optional_cols.items():
        if col and col not in df.columns:
            return _finish(
                _soft_error(
                    f'Column not found in data: "{col}"',
                    stats=full_stats,
                    x_column=x_col,
                    y_column=y_col,
                    theme=theme,
                ),
                f"missing_{label}_column",
            )

    plot_cols = [x_col, y_col]
    for col in (color_col, text_col, group_col):
        if col and col not in plot_cols:
            plot_cols.append(col)

    plot_df = df[plot_cols].dropna(subset=[x_col, y_col])
    if plot_df.empty:
        return _finish(
            _soft_error(
                "No rows remain after removing null values in the X and Y columns.",
                stats=full_stats,
                x_column=x_col,
                y_column=y_col,
                theme=theme,
            ),
            "empty_after_dropna",
        )

    if mode in {"lines", "lines+markers"}:
        plot_df = plot_df.sort_values(by=x_col, kind="mergesort")

    _log_step(
        "plotly build start",
        plot_rows=len(plot_df),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )
    t_plot = time.monotonic()
    try:
        scatter_kwargs: dict[str, Any] = {"x": x_col, "y": y_col}

        # Group column splits traces; color column encodes marker color when no group.
        if group_col:
            scatter_kwargs["color"] = group_col
        elif color_col:
            scatter_kwargs["color"] = color_col

        if color_col and color_col != group_col:
            scatter_kwargs["hover_data"] = [color_col]
        if text_col:
            scatter_kwargs["text"] = text_col

        fig = px.scatter(plot_df, **scatter_kwargs)

        trace_mode = mode
        trace_updates: dict[str, Any] = {
            "mode": trace_mode,
            "marker": {"size": marker_size},
        }
        if mode in {"lines", "lines+markers"}:
            trace_updates["line_shape"] = DEFAULT_LINE_SHAPE
            trace_updates["line"] = {"dash": DEFAULT_LINE_DASH}
        if mode == "markers+text":
            trace_updates["textposition"] = text_position

        fig.update_traces(**trace_updates)

        layout_kwargs: dict[str, Any] = {
            "title": f"{y_col} × {x_col}",
            "autosize": True,
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
        }
        if group_col:
            layout_kwargs["scattermode"] = "group"
            if scatter_gap is not None:
                layout_kwargs["scattergap"] = scatter_gap

        if theme == "none":
            fig.update_layout(**layout_kwargs)
        else:
            fig.update_layout(template=theme, **layout_kwargs)

        plotly_figure = _figure_to_plotly_dict(fig)
    except Exception:
        logger.exception("[SCATTER_PLOT] | plotly build raised")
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
        "x_column": x_col,
        "y_column": y_col,
        "theme": theme,
        "mode": mode,
        "marker_size": marker_size,
    }
    if color_col:
        result["color_column"] = color_col
    if text_col:
        result["text_column"] = text_col
    if mode == "markers+text":
        result["text_position"] = text_position
    if group_col:
        result["group_column"] = group_col
    if scatter_gap is not None and group_col:
        result["scatter_gap"] = scatter_gap
    if upstream_stats:
        result["upstream_stats"] = upstream_stats
    return _finish(result, "success")
