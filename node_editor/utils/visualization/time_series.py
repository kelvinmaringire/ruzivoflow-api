"""
Time series node: builds Plotly JSON for TimeSeriesNodePanel.vue (Plotly.react).

Keep layout defaults in sync with ruzivoflow-web
src/components/Editor/Visualization/utils/timeSeriesChartConfig.js.

PUT .../node_item/form_data/<id>/ with date_column (or x_column), y_columns (or y_column),
theme, mode, rangeslider, rangeselector, connect_gaps, x_range_start, x_range_end, and input_data.
Loads upstream data via _load_input_dataframe (parent parquet preferred).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, List, Optional

import pandas as pd
import plotly.express as px
from plotly.io.json import to_json_plotly

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.python_code import _load_input_dataframe
from node_editor.utils.visualization.form_data_hooks import (
    PlotlyFormDataUpdateContext,
    register_form_data_hooks,
)

logger = logging.getLogger(__name__)

TIME_SERIES_DEBUG = os.getenv("TIME_SERIES_DEBUG", "0") == "1"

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

VALID_MODES = frozenset({"lines", "markers", "lines+markers"})

DEFAULT_THEME = "plotly_dark"
DEFAULT_MODE = "lines"
MAX_Y_COLUMNS = 12

# Layout chrome — mirror timeSeriesChartConfig.js
LAYOUT_MARGIN_TOP_WITH_SELECTOR = 96
LAYOUT_MARGIN_TOP_DEFAULT = 56
LAYOUT_MARGIN_BOTTOM_WITH_SLIDER = 80
LAYOUT_MARGIN_BOTTOM_DEFAULT = 48
LAYOUT_MARGIN_LEFT = 56
LAYOUT_MARGIN_RIGHT_DEFAULT = 24
LAYOUT_MARGIN_RIGHT_WITH_LEGEND = 100
RANGE_SLIDER_THICKNESS = 0.065
RANGE_SELECTOR_Y = 1.14
TITLE_Y_WITH_SELECTOR = 0.995
TITLE_Y_DEFAULT = 0.98

_X_RANGE_START_KEYS = ("x_range_start", "xRangeStart", "range_x_start", "rangeXStart")
_X_RANGE_END_KEYS = ("x_range_end", "xRangeEnd", "range_x_end", "rangeXEnd")


def _log_step(step: str, *, level: int = logging.INFO, **extra: Any) -> None:
    """Emit a single-line milestone to the container terminal (docker compose logs)."""
    if level == logging.DEBUG and not TIME_SERIES_DEBUG:
        return
    parts = ["[TIME_SERIES]", step]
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


def _resolve_mode(form_data: dict) -> str:
    raw = _pick(form_data, "mode", "line_mode", "lineMode")
    if isinstance(raw, str):
        mode = raw.strip()
        if mode in VALID_MODES:
            return mode
    return DEFAULT_MODE


def _resolve_bool(form_data: dict, *keys: str, default: bool = False) -> bool:
    raw = _pick(form_data, *keys, default=default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _resolve_optional_str(form_data: dict, *keys: str) -> Optional[str]:
    raw = _pick(form_data, *keys)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _resolve_date_column(form_data: dict) -> Optional[str]:
    return _resolve_optional_str(
        form_data,
        "date_column",
        "dateColumn",
        "x_column",
        "xColumn",
    )


def _resolve_y_columns(form_data: dict, column_names: List[str]) -> List[str]:
    raw_list = _pick(form_data, "y_columns", "yColumns")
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

    single = _resolve_optional_str(form_data, "y_column", "yColumn")
    if single and single in column_names:
        return [single]
    return []


def _summarize_form_data(form_data: dict) -> dict:
    """Safe summary for logs (no html_table body)."""
    input_data = form_data.get("input_data") or {}
    stats = input_data.get("stats") or {}
    column_names = stats.get("column_names") or []
    return {
        "node_item_id": _pick(form_data, "node_item_id", "nodeItemId"),
        "date_column": _resolve_date_column(form_data),
        "y_columns": _resolve_y_columns(form_data, list(column_names)),
        "theme": _resolve_theme(form_data),
        "mode": _resolve_mode(form_data),
        "connect_gaps": _resolve_bool(form_data, "connect_gaps", "connectGaps"),
        "rangeslider": _resolve_bool(
            form_data,
            "rangeslider",
            "range_slider",
            "rangeSlider",
            "rangeslider_visible",
            "rangesliderVisible",
            default=True,
        ),
        "rangeselector": _resolve_bool(
            form_data,
            "rangeselector",
            "range_selector",
            "rangeSelector",
            default=True,
        ),
        "x_range_start": _resolve_optional_str(form_data, *_X_RANGE_START_KEYS),
        "x_range_end": _resolve_optional_str(form_data, *_X_RANGE_END_KEYS),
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
    return {
        "has_plotly_figure": fig is not None and trace_count > 0,
        "trace_count": trace_count,
        "message": result.get("message") or result.get("error"),
        "stats_rows": (result.get("stats") or {}).get("rows"),
        "date_column": result.get("date_column"),
        "y_columns": result.get("y_columns"),
        "mode": result.get("mode"),
        "rangeslider": result.get("rangeslider"),
        "rangeselector": result.get("rangeselector"),
    }


def _figure_to_plotly_dict(fig) -> dict:
    """JSON-safe {data, layout} for plotly.js."""
    return json.loads(to_json_plotly(fig))


def _coerce_datetime_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce")


_LIGHT_THEMES = frozenset({"plotly", "plotly_white", "simple_white", "ggplot2", "seaborn"})


def _is_light_theme(theme: str) -> bool:
    return theme in _LIGHT_THEMES


def _default_range_selector(theme: str) -> dict:
    light = _is_light_theme(theme)
    return {
        "buttons": [
            {"count": 1, "label": "1m", "step": "month", "stepmode": "backward"},
            {"count": 6, "label": "6m", "step": "month", "stepmode": "backward"},
            {"count": 1, "label": "YTD", "step": "year", "stepmode": "todate"},
            {"count": 1, "label": "1y", "step": "year", "stepmode": "backward"},
            {"step": "all"},
        ],
        "bgcolor": "rgba(0,0,0,0)",
        "activecolor": "rgba(99, 102, 241, 0.22)" if light else "rgba(99, 102, 241, 0.38)",
        "bordercolor": "rgba(100, 116, 139, 0.45)" if light else "rgba(148, 163, 184, 0.4)",
        "borderwidth": 1,
        "font": {"color": "#334155" if light else "#e2e8f0", "size": 11},
        "x": 0,
        "xanchor": "left",
        "y": RANGE_SELECTOR_Y,
        "yanchor": "top",
    }


def _rangeslider_config(theme: str) -> dict:
    light = _is_light_theme(theme)
    return {
        "visible": True,
        "thickness": RANGE_SLIDER_THICKNESS,
        "bgcolor": "rgba(241, 245, 249, 0.95)" if light else "rgba(15, 23, 42, 0.92)",
        "bordercolor": "rgba(100, 116, 139, 0.35)" if light else "rgba(148, 163, 184, 0.28)",
        "borderwidth": 1,
    }


def _layout_margins(*, rangeslider: bool, rangeselector: bool, show_legend: bool) -> dict[str, int]:
    top = LAYOUT_MARGIN_TOP_WITH_SELECTOR if rangeselector else LAYOUT_MARGIN_TOP_DEFAULT
    bottom = LAYOUT_MARGIN_BOTTOM_WITH_SLIDER if rangeslider else LAYOUT_MARGIN_BOTTOM_DEFAULT
    right = LAYOUT_MARGIN_RIGHT_WITH_LEGEND if show_legend else LAYOUT_MARGIN_RIGHT_DEFAULT
    return {"t": top, "r": right, "b": bottom, "l": LAYOUT_MARGIN_LEFT}


def _apply_xaxis_options(
    fig,
    *,
    theme: str,
    rangeslider: bool,
    rangeselector: bool,
    x_range_start: Optional[str],
    x_range_end: Optional[str],
) -> None:
    xaxis_kwargs: dict[str, Any] = {"type": "date"}

    if rangeslider:
        xaxis_kwargs["rangeslider"] = _rangeslider_config(theme)
    if rangeselector:
        xaxis_kwargs["rangeselector"] = _default_range_selector(theme)
    if x_range_start or x_range_end:
        xaxis_kwargs["range"] = [x_range_start, x_range_end]

    fig.update_xaxes(**xaxis_kwargs)
    fig.update_traces(hovertemplate="%{x|%B %d, %Y}<br>%{y}<extra></extra>")
    fig.update_layout(hovermode="x unified")


def _column_error(
    message: str,
    *,
    full_stats: dict,
    date_col: str,
    y_cols: list[str],
    theme: str,
) -> dict:
    return _soft_error(
        message,
        stats=full_stats,
        date_column=date_col,
        x_column=date_col,
        y_columns=y_cols,
        theme=theme,
    )


def init_time_series_from_parent(node_item: NodeItem) -> dict:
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


def time_series(form_data: dict) -> dict:
    """
    Build response_data for the Time Series panel (Generate chart).

    Coerces the date column to datetime and builds Plotly scatter line traces on a date axis.
    Soft validation failures return message + plotly_figure: null (no HTTP 4xx).
    """
    t0 = time.monotonic()

    def _finish(result: dict, step: str) -> dict:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        _log_step(
            f"time_series done ({step})",
            elapsed_ms=elapsed_ms,
            **_summarize_response(result),
        )
        if TIME_SERIES_DEBUG:
            try:
                payload_bytes = len(json.dumps(result, default=str))
            except Exception as enc_err:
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

    _log_step("time_series start", **_summarize_form_data(form_data))

    if _pick(form_data, "node_item_id", "nodeItemId") is None:
        raise ValueError("node_item_id is required.")

    date_col = _resolve_date_column(form_data)
    theme = _resolve_theme(form_data)
    mode = _resolve_mode(form_data)
    connect_gaps = _resolve_bool(form_data, "connect_gaps", "connectGaps")
    rangeslider = _resolve_bool(
        form_data,
        "rangeslider",
        "range_slider",
        "rangeSlider",
        "rangeslider_visible",
        "rangesliderVisible",
        default=True,
    )
    rangeselector = _resolve_bool(
        form_data,
        "rangeselector",
        "range_selector",
        "rangeSelector",
        default=True,
    )
    x_range_start = _resolve_optional_str(form_data, *_X_RANGE_START_KEYS)
    x_range_end = _resolve_optional_str(form_data, *_X_RANGE_END_KEYS)

    if not date_col:
        return _finish(
            _soft_error(
                "Choose a date column and at least one value column that does not duplicate it.",
            ),
            "validation",
        )

    t_load = time.monotonic()
    df, err = _load_input_dataframe(form_data)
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

    if not y_cols or date_col in y_cols:
        return _finish(
            _soft_error(
                "Choose a date column and at least one value column that does not duplicate it.",
            ),
            "validation",
        )

    if date_col not in df.columns:
        return _finish(
            _column_error(
                f'Column not found in data: "{date_col}"',
                full_stats=full_stats,
                date_col=date_col,
                y_cols=y_cols,
                theme=theme,
            ),
            "missing_date_column",
        )

    for y_col in y_cols:
        if y_col not in df.columns:
            return _finish(
                _column_error(
                    f'Column not found in data: "{y_col}"',
                    full_stats=full_stats,
                    date_col=date_col,
                    y_cols=y_cols,
                    theme=theme,
                ),
                "missing_y_column",
            )

    plot_cols = [date_col, *y_cols]
    plot_df = df[plot_cols].copy()
    plot_df[date_col] = _coerce_datetime_series(plot_df[date_col])
    plot_df = plot_df.loc[plot_df[date_col].notna()]
    if plot_df.empty:
        return _finish(
            _column_error(
                f'Date column "{date_col}" could not be parsed as datetime.',
                full_stats=full_stats,
                date_col=date_col,
                y_cols=y_cols,
                theme=theme,
            ),
            "invalid_date_column",
        )

    for y_col in y_cols:
        plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
    plot_df = plot_df.loc[plot_df[y_cols].notna().any(axis=1)]
    if plot_df.empty:
        return _finish(
            _column_error(
                "No rows remain with valid dates and numeric values.",
                full_stats=full_stats,
                date_col=date_col,
                y_cols=y_cols,
                theme=theme,
            ),
            "empty_after_filter",
        )

    plot_df = plot_df.sort_values(by=date_col, kind="mergesort")

    t_plot = time.monotonic()
    try:
        line_y = y_cols[0] if len(y_cols) == 1 else y_cols
        fig = px.line(plot_df, x=date_col, y=line_y)
        fig.update_traces(mode=mode, connectgaps=connect_gaps)

        if len(y_cols) == 1:
            title = f"{y_cols[0]} over {date_col}"
        else:
            title = f"{len(y_cols)} series over {date_col}"

        layout_kwargs: dict[str, Any] = {
            "title": {
                "text": title,
                "x": 0.01,
                "xanchor": "left",
                "y": TITLE_Y_WITH_SELECTOR if rangeselector else TITLE_Y_DEFAULT,
                "yanchor": "top",
            },
            "autosize": True,
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "xaxis_title": date_col,
            "margin": _layout_margins(
                rangeslider=rangeslider,
                rangeselector=rangeselector,
                show_legend=len(y_cols) > 1,
            ),
        }
        if theme == "none":
            fig.update_layout(**layout_kwargs)
        else:
            fig.update_layout(template=theme, **layout_kwargs)

        _apply_xaxis_options(
            fig,
            theme=theme,
            rangeslider=rangeslider,
            rangeselector=rangeselector,
            x_range_start=x_range_start,
            x_range_end=x_range_end,
        )

        plotly_figure = _figure_to_plotly_dict(fig)
    except Exception:
        logger.exception("[TIME_SERIES] | plotly build raised")
        raise

    plot_ms = int((time.monotonic() - t_plot) * 1000)
    _log_step(
        "plotly build done",
        plot_ms=plot_ms,
        trace_count=len(plotly_figure.get("data", [])),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
    )

    result: dict[str, Any] = {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "stats": full_stats,
        "date_column": date_col,
        "x_column": date_col,
        "y_column": y_cols[0],
        "y_columns": y_cols,
        "theme": theme,
        "mode": mode,
        "connect_gaps": connect_gaps,
        "rangeslider": rangeslider,
        "rangeselector": rangeselector,
    }
    if x_range_start:
        result["x_range_start"] = x_range_start
    if x_range_end:
        result["x_range_end"] = x_range_end
    if upstream_stats:
        result["upstream_stats"] = upstream_stats
    return _finish(result, "success")


def _time_series_form_data_update_context(*, pk, form_data: dict):
    summary = _summarize_form_data(form_data if isinstance(form_data, dict) else {})
    return PlotlyFormDataUpdateContext(
        tag="TIME_SERIES",
        pk=pk,
        log_start=lambda: logger.info(
            "[TIME_SERIES] PUT form_data start | pk=%s node_item_id=%s date=%s y=%s theme=%s",
            pk,
            summary.get("node_item_id"),
            summary.get("date_column"),
            summary.get("y_columns"),
            summary.get("theme"),
        ),
    )


register_form_data_hooks("time_series", _time_series_form_data_update_context)
