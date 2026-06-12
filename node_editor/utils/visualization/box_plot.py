"""
Box plot node: builds Plotly JSON for BoxPlotNodePanel.vue (Plotly.react).

PUT .../node_item/form_data/<id>/ with y_columns, optional category_column (x_column)
and group_column, theme, orientation, boxpoints, boxmean, boxmode, jitter, pointpos,
and input_data.
Loads upstream data via _load_input_dataframe (parent parquet preferred).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
from plotly.io.json import to_json_plotly

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.python_code import _load_input_dataframe

logger = logging.getLogger(__name__)

BOX_PLOT_DEBUG = os.getenv("BOX_PLOT_DEBUG", "0") == "1"

SERIES_COL = "_series"
VALUE_COL = "_value"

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

VALID_BOXPOINTS = frozenset({"outliers", "all", "suspectedoutliers", "false", "none"})

VALID_ORIENTATIONS = frozenset({"v", "vertical", "h", "horizontal"})

VALID_BOXMEAN = frozenset({"false", "true", "sd", "none"})

VALID_BOXMODES = frozenset({"group", "overlay"})

DEFAULT_THEME = "plotly_dark"
DEFAULT_ORIENTATION = "v"
DEFAULT_BOXMODE = "group"
DEFAULT_JITTER = 0.3
DEFAULT_POINTPOS = -1.8
MAX_Y_COLUMNS = 12


def _log_step(step: str, *, level: int = logging.INFO, **extra: Any) -> None:
    """Emit a single-line milestone to the container terminal (docker compose logs)."""
    if level == logging.DEBUG and not BOX_PLOT_DEBUG:
        return
    parts = ["[BOX_PLOT]", step]
    if extra:
        parts.append(" ".join(f"{k}={v}" for k, v in extra.items()))
    msg = " | ".join(parts)
    logger.log(level, msg)
    if level >= logging.INFO:
        print(msg, flush=True)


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


def _resolve_optional_str(form_data: dict, *keys: str) -> Optional[str]:
    raw = _pick(form_data, *keys)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _resolve_category_column(form_data: dict) -> Optional[str]:
    return _resolve_optional_str(
        form_data,
        "x_column",
        "xColumn",
        "category_column",
        "categoryColumn",
    )


def _resolve_group_column(form_data: dict) -> Optional[str]:
    return _resolve_optional_str(form_data, "group_column", "groupColumn")


def _resolve_y_columns(form_data: dict, column_names: List[str]) -> List[str]:
    raw_list = _pick(
        form_data,
        "y_columns",
        "yColumns",
        "values_columns",
        "valuesColumns",
    )
    out: List[str] = []
    if raw_list is not None:
        if isinstance(raw_list, str):
            parts = [p.strip() for p in raw_list.split(",") if p.strip()]
        elif isinstance(raw_list, list):
            parts = [str(p).strip() for p in raw_list if p is not None and str(p).strip()]
        else:
            parts = []
        seen: set[str] = set()
        for col in parts:
            if col in column_names and col not in seen:
                out.append(col)
                seen.add(col)
        if out:
            return out[:MAX_Y_COLUMNS]

    single = _resolve_optional_str(
        form_data,
        "y_column",
        "yColumn",
        "values_column",
        "valuesColumn",
    )
    if single and single in column_names:
        return [single]
    return []


def _resolve_boxpoints(form_data: dict) -> Any:
    raw = _pick(form_data, "boxpoints", "box_points", "boxPoints", "points")
    if raw is None:
        return False
    if isinstance(raw, bool):
        return False if not raw else "all"
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in VALID_BOXPOINTS:
            return False if val in {"false", "none"} else val
    return False


def _resolve_orientation(form_data: dict) -> str:
    raw = _pick(form_data, "orientation", "box_orientation", "boxOrientation", default=DEFAULT_ORIENTATION)
    if not isinstance(raw, str):
        return DEFAULT_ORIENTATION
    orient = raw.strip().lower()
    if orient in {"h", "horizontal"}:
        return "h"
    return "v"


def _resolve_boxmean(form_data: dict) -> Any:
    raw = _pick(form_data, "boxmean", "box_mean", "boxMean")
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in VALID_BOXMEAN:
            if val in {"false", "none"}:
                return False
            if val == "true":
                return True
            return "sd"
    return False


def _resolve_boxmode(form_data: dict) -> str:
    raw = _pick(form_data, "boxmode", "box_mode", "boxMode", default=DEFAULT_BOXMODE)
    if not isinstance(raw, str):
        return DEFAULT_BOXMODE
    mode = raw.strip().lower()
    if mode in VALID_BOXMODES:
        return mode
    return DEFAULT_BOXMODE


def _resolve_jitter(form_data: dict) -> float:
    raw = _pick(form_data, "jitter", default=DEFAULT_JITTER)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_JITTER
    return max(0.0, min(1.0, val))


def _resolve_pointpos(form_data: dict) -> float:
    raw = _pick(form_data, "pointpos", "point_pos", "pointPos", default=DEFAULT_POINTPOS)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return DEFAULT_POINTPOS


def _summarize_form_data(form_data: dict) -> dict:
    """Safe summary for logs (no html_table body)."""
    input_data = form_data.get("input_data") or {}
    stats = input_data.get("stats") or {}
    column_names = stats.get("column_names") or []
    return {
        "node_item_id": _pick(form_data, "node_item_id", "nodeItemId"),
        "y_columns": _resolve_y_columns(form_data, list(column_names)),
        "category_column": _resolve_category_column(form_data),
        "group_column": _resolve_group_column(form_data),
        "theme": _resolve_theme(form_data),
        "orientation": _resolve_orientation(form_data),
        "boxpoints": _resolve_boxpoints(form_data),
        "boxmean": _resolve_boxmean(form_data),
        "boxmode": _resolve_boxmode(form_data),
        "jitter": _resolve_jitter(form_data),
        "pointpos": _resolve_pointpos(form_data),
        "input_data_keys": sorted(input_data.keys()) if isinstance(input_data, dict) else [],
        "input_parquet_file_id": input_data.get("parquet_file_id"),
        "input_rows": stats.get("rows"),
        "input_columns": stats.get("columns"),
        "input_column_count": len(column_names),
        "has_html_table": bool(input_data.get("html_table")),
    }


def _summarize_response(result: dict) -> dict:
    fig = result.get("plotly_figure")
    trace_count = len(fig.get("data", [])) if isinstance(fig, dict) else 0
    trace0 = fig.get("data", [{}])[0] if trace_count else {}
    return {
        "has_plotly_figure": fig is not None and trace_count > 0,
        "trace_count": trace_count,
        "trace_type": trace0.get("type"),
        "message": result.get("message") or result.get("error"),
        "stats_rows": (result.get("stats") or {}).get("rows"),
        "y_columns": result.get("y_columns"),
        "x_column": result.get("x_column"),
        "group_column": result.get("group_column"),
        "boxpoints": result.get("boxpoints"),
        "orientation": result.get("orientation"),
    }


def _figure_to_plotly_dict(fig) -> dict:
    """JSON-safe {data, layout} for plotly.js."""
    return json.loads(to_json_plotly(fig))


def _prepare_plot_frame(
    df: pd.DataFrame,
    *,
    y_cols: List[str],
    category_col: Optional[str],
    group_col: Optional[str],
) -> pd.DataFrame:
    id_cols = [c for c in (category_col, group_col) if c]
    plot_df = df[[*id_cols, *y_cols]].copy()
    for col in y_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    plot_df = plot_df.loc[plot_df[y_cols].notna().any(axis=1)]
    return plot_df


def _melt_value_columns(
    plot_df: pd.DataFrame,
    *,
    y_cols: List[str],
    category_col: Optional[str],
    group_col: Optional[str],
) -> pd.DataFrame:
    id_cols = [c for c in (category_col, group_col) if c]
    melted = plot_df.melt(
        id_vars=id_cols,
        value_vars=y_cols,
        var_name=SERIES_COL,
        value_name=VALUE_COL,
    )
    return melted.loc[melted[VALUE_COL].notna()]


def _build_box_figure(
    plot_df: pd.DataFrame,
    *,
    y_cols: List[str],
    category_col: Optional[str],
    group_col: Optional[str],
    boxpoints: Any,
) -> Any:
    box_kwargs: dict[str, Any] = {}

    if len(y_cols) == 1:
        y_col = y_cols[0]
        if category_col and group_col:
            box_kwargs = {"x": category_col, "y": y_col, "color": group_col}
        elif category_col:
            box_kwargs = {"x": category_col, "y": y_col}
        elif group_col:
            box_kwargs = {"x": group_col, "y": y_col}
        else:
            box_kwargs = {"y": y_col}
        data = plot_df
    else:
        melted = _melt_value_columns(
            plot_df,
            y_cols=y_cols,
            category_col=category_col,
            group_col=group_col,
        )
        data = melted
        if category_col and group_col:
            box_kwargs = {
                "x": category_col,
                "y": VALUE_COL,
                "color": group_col,
                "facet_col": SERIES_COL,
            }
        elif category_col:
            box_kwargs = {"x": category_col, "y": VALUE_COL, "color": SERIES_COL}
        elif group_col:
            box_kwargs = {"x": SERIES_COL, "y": VALUE_COL, "color": group_col}
        else:
            box_kwargs = {"x": SERIES_COL, "y": VALUE_COL}

    if boxpoints is not False:
        box_kwargs["points"] = boxpoints

    return px.box(data, **box_kwargs)


def _chart_title(
    y_cols: List[str],
    category_col: Optional[str],
    group_col: Optional[str],
) -> str:
    if len(y_cols) == 1:
        series_label = y_cols[0]
    else:
        series_label = f"{len(y_cols)} series"
    if category_col and group_col:
        return f"{series_label} by {category_col} and {group_col}"
    if category_col:
        return f"{series_label} by {category_col}"
    if group_col:
        return f"{series_label} by {group_col}"
    if len(y_cols) == 1:
        return f"Distribution of {y_cols[0]}"
    return f"Distribution of {len(y_cols)} value columns"


def init_box_plot_from_parent(node_item: NodeItem) -> dict:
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


def box_plot(form_data: dict) -> dict:
    """
    Build response_data for the Box Plot panel (Generate chart).

    Uses px.box per Plotly docs with one or more value columns and optional category/group.
    Soft validation failures return message + plotly_figure: null (no HTTP 4xx).
    """
    t0 = time.monotonic()

    def _finish(result: dict, step: str) -> dict:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        summary = _summarize_response(result)
        _log_step(
            f"box_plot done ({step})",
            elapsed_ms=elapsed_ms,
            **summary,
        )
        if BOX_PLOT_DEBUG:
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

    _log_step("box_plot start", **_summarize_form_data(form_data))

    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        _log_step("box_plot fail", reason="missing node_item_id")
        raise ValueError("node_item_id is required.")

    try:
        node_item = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist:
        _log_step("box_plot fail", reason="node not found", node_item_id=node_item_id)
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.") from None

    category_col = _resolve_category_column(form_data)
    group_col = _resolve_group_column(form_data)
    theme = _resolve_theme(form_data)
    boxpoints = _resolve_boxpoints(form_data)
    orientation = _resolve_orientation(form_data)
    boxmean = _resolve_boxmean(form_data)
    boxmode = _resolve_boxmode(form_data)
    jitter = _resolve_jitter(form_data)
    pointpos = _resolve_pointpos(form_data)

    _log_step(
        "node_item loaded",
        node_item_id=node_item_id,
        html_id=node_item.html_id,
        parent_id=node_item.parent_id,
        category_column=category_col,
        group_column=group_col,
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )

    _log_step("load_input_dataframe start", elapsed_ms=int((time.monotonic() - t0) * 1000))
    t_load = time.monotonic()
    try:
        df, err = _load_input_dataframe(form_data)
    except Exception:
        logger.exception("[BOX_PLOT] | load_input_dataframe raised")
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
    y_cols = _resolve_y_columns(form_data, list(df.columns))

    if not y_cols:
        return _finish(
            _soft_error(
                "Choose at least one value column; category and group must not duplicate values.",
            ),
            "validation",
        )

    used = set(y_cols)
    if category_col and category_col in used:
        return _finish(
            _soft_error(
                "Choose at least one value column; category and group must not duplicate values.",
            ),
            "validation",
        )
    if group_col and (group_col in used or group_col == category_col):
        return _finish(
            _soft_error(
                "Choose at least one value column; category and group must not duplicate values.",
            ),
            "validation",
        )

    if len(y_cols) != len(set(y_cols)):
        return _finish(
            _soft_error("Value columns must be distinct from one another."),
            "validation",
        )

    for label, col in (("category", category_col), ("group", group_col)):
        if col and col not in df.columns:
            return _finish(
                _soft_error(
                    f'Column not found in data: "{col}"',
                    stats=full_stats,
                    y_columns=y_cols,
                    x_column=category_col,
                    category_column=category_col,
                    group_column=group_col,
                    theme=theme,
                ),
                f"missing_{label}_column",
            )

    for y_col in y_cols:
        if y_col not in df.columns:
            return _finish(
                _soft_error(
                    f'Column not found in data: "{y_col}"',
                    stats=full_stats,
                    y_columns=y_cols,
                    x_column=category_col,
                    category_column=category_col,
                    group_column=group_col,
                    theme=theme,
                ),
                "missing_y_column",
            )

    plot_df = _prepare_plot_frame(
        df,
        y_cols=y_cols,
        category_col=category_col,
        group_col=group_col,
    )
    if plot_df.empty:
        return _finish(
            _soft_error(
                "Value columns must contain numeric data.",
                stats=full_stats,
                y_columns=y_cols,
                x_column=category_col,
                category_column=category_col,
                group_column=group_col,
                theme=theme,
            ),
            "non_numeric_y",
        )

    _log_step(
        "dataframe ready",
        rows=full_stats["rows"],
        columns=full_stats["columns"],
        plot_rows=len(plot_df),
        y_columns=y_cols,
        category_column=category_col,
        group_column=group_col,
        theme=theme,
        boxpoints=boxpoints,
        orientation=orientation,
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )

    _log_step(
        "plotly build start",
        plot_rows=len(plot_df),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )
    t_plot = time.monotonic()
    try:
        fig = _build_box_figure(
            plot_df,
            y_cols=y_cols,
            category_col=category_col,
            group_col=group_col,
            boxpoints=boxpoints,
        )

        trace_updates: dict[str, Any] = {"type": "box"}
        if boxmean is not False:
            trace_updates["boxmean"] = boxmean
        if orientation == "h":
            trace_updates["orientation"] = "h"
        if boxpoints is not False:
            trace_updates["boxpoints"] = boxpoints
            trace_updates["jitter"] = jitter
            trace_updates["pointpos"] = pointpos

        fig.update_traces(**trace_updates)

        layout_kwargs: dict[str, Any] = {
            "title": _chart_title(y_cols, category_col, group_col),
            "autosize": True,
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
        }
        if group_col or (len(y_cols) > 1 and category_col):
            layout_kwargs["boxmode"] = boxmode

        if theme == "none":
            fig.update_layout(**layout_kwargs)
        else:
            fig.update_layout(template=theme, **layout_kwargs)

        plotly_figure = _figure_to_plotly_dict(fig)
    except Exception:
        logger.exception("[BOX_PLOT] | plotly build raised")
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
        "y_columns": y_cols,
        "values_columns": y_cols,
        "y_column": y_cols[0],
        "values_column": y_cols[0],
        "theme": theme,
        "orientation": orientation,
        "boxpoints": boxpoints,
        "boxmean": boxmean,
        "jitter": jitter,
        "pointpos": pointpos,
    }
    if category_col:
        result["x_column"] = category_col
        result["category_column"] = category_col
    if group_col:
        result["group_column"] = group_col
        result["boxmode"] = boxmode
    if upstream_stats:
        result["upstream_stats"] = upstream_stats
    return _finish(result, "success")
