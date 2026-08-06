"""
Heatmap node: builds Plotly JSON for HeatMapNodePanel.vue (Plotly.react).

PUT .../node_item/form_data/<id>/ with x_column, y_column, z_column (values_column),
theme, colorscale, showscale, reversescale, hoverongaps, and input_data.
Loads upstream data via _load_input_dataframe (parent parquet preferred).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.io.json import to_json_plotly

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.python_code import _load_input_dataframe
from node_editor.utils.visualization.form_data_hooks import (
    PlotlyFormDataUpdateContext,
    register_form_data_hooks,
)

logger = logging.getLogger(__name__)

HEATMAP_DEBUG = os.getenv("HEATMAP_DEBUG", "0") == "1"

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

VALID_AGG_FUNCS = frozenset({"mean", "sum", "count", "min", "max", "median"})

DEFAULT_THEME = "plotly_dark"
# Matches the panel default in Visualization/utils/heatmapChartConfig.js and the
# heatmap node schema in formData.js — this is the fallback for a payload that
# omits colorscale, so it has to agree with what the panel would have sent.
DEFAULT_COLORSCALE = "Hot"
DEFAULT_AGG_FUNC = "mean"


def _log_step(step: str, *, level: int = logging.INFO, **extra: Any) -> None:
    """Emit a single-line milestone to the container terminal (docker compose logs)."""
    if level == logging.DEBUG and not HEATMAP_DEBUG:
        return
    parts = ["[HEATMAP]", step]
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


def _resolve_colorscale(form_data: dict) -> str:
    raw = _pick(
        form_data,
        "colorscale",
        "color_scale",
        "colorScale",
        default=DEFAULT_COLORSCALE,
    )
    if not isinstance(raw, str):
        return DEFAULT_COLORSCALE
    scale = raw.strip()
    return scale or DEFAULT_COLORSCALE


def _resolve_bool(form_data: dict, *keys: str, default: bool = False) -> bool:
    raw = _pick(form_data, *keys, default=default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _resolve_aggfunc(form_data: dict) -> str:
    raw = _pick(form_data, "aggfunc", "agg_func", "aggFunc", "aggregation", default=DEFAULT_AGG_FUNC)
    if not isinstance(raw, str):
        return DEFAULT_AGG_FUNC
    func = raw.strip().lower()
    if func in VALID_AGG_FUNCS:
        return func
    return DEFAULT_AGG_FUNC


def _resolve_column(form_data: dict, *keys: str) -> Optional[str]:
    raw = _pick(form_data, *keys)
    if raw is None:
        return None
    col = str(raw).strip()
    return col or None


def _resolve_z_column(form_data: dict) -> Optional[str]:
    return _resolve_column(
        form_data,
        "z_column",
        "zColumn",
        "values_column",
        "valuesColumn",
        "value_column",
        "valueColumn",
    )


def _summarize_form_data(form_data: dict) -> dict:
    """Safe summary for logs (no html_table body)."""
    input_data = form_data.get("input_data") or {}
    stats = input_data.get("stats") or {}
    return {
        "node_item_id": _pick(form_data, "node_item_id", "nodeItemId"),
        "x_column": _resolve_column(form_data, "x_column", "xColumn"),
        "y_column": _resolve_column(form_data, "y_column", "yColumn"),
        "z_column": _resolve_z_column(form_data),
        "theme": _resolve_theme(form_data),
        "colorscale": _resolve_colorscale(form_data),
        "showscale": _resolve_bool(form_data, "showscale", "show_scale", "showScale", default=True),
        "reversescale": _resolve_bool(form_data, "reversescale", "reverse_scale", "reverseScale"),
        "hoverongaps": _resolve_bool(form_data, "hoverongaps", "hover_on_gaps", "hoverOnGaps"),
        "aggfunc": _resolve_aggfunc(form_data),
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
        "z_column": result.get("z_column"),
        "colorscale": result.get("colorscale"),
        "showscale": result.get("showscale"),
        "reversescale": result.get("reversescale"),
        "hoverongaps": result.get("hoverongaps"),
    }


def _figure_to_plotly_dict(fig) -> dict:
    """JSON-safe {data, layout} for plotly.js."""
    return json.loads(to_json_plotly(fig))


def _apply_layout(fig, *, theme: str, title: str) -> None:
    layout_kwargs: dict[str, Any] = {
        "title": title,
        "autosize": True,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
    }
    if theme == "none":
        fig.update_layout(**layout_kwargs)
    else:
        fig.update_layout(template=theme, **layout_kwargs)
    fig.update_xaxes(side="top")


def _pivot_heatmap(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    z_col: str,
    aggfunc: str,
) -> tuple[pd.DataFrame, list, list]:
    work = df[[x_col, y_col, z_col]].copy()
    work = work.dropna(subset=[x_col, y_col])
    if work.empty:
        raise ValueError("No rows remain after removing null values in the X and Y columns.")

    numeric_z = pd.to_numeric(work[z_col], errors="coerce")
    if numeric_z.isna().all():
        raise ValueError(f'Values column "{z_col}" must contain numeric data.')
    work[z_col] = numeric_z

    pivot = pd.pivot_table(
        work,
        index=y_col,
        columns=x_col,
        values=z_col,
        aggfunc=aggfunc,
        dropna=False,
    )
    if pivot.empty:
        raise ValueError("Pivot table is empty for the selected columns.")

    x_labels = [str(c) for c in pivot.columns.tolist()]
    y_labels = [str(i) for i in pivot.index.tolist()]
    return pivot, x_labels, y_labels


def init_heatmap_from_parent(node_item: NodeItem) -> dict:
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


def heatmap(form_data: dict) -> dict:
    """
    Build response_data for the Heatmap panel (Generate chart).

    Pivots x_column × y_column with z_column values into a Plotly heatmap trace.
    Soft validation failures return message + plotly_figure: null (no HTTP 4xx).
    """
    t0 = time.monotonic()

    def _finish(result: dict, step: str) -> dict:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        _log_step(
            f"heatmap done ({step})",
            elapsed_ms=elapsed_ms,
            **_summarize_response(result),
        )
        if HEATMAP_DEBUG:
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

    _log_step("heatmap start", **_summarize_form_data(form_data))

    if _pick(form_data, "node_item_id", "nodeItemId") is None:
        raise ValueError("node_item_id is required.")

    theme = _resolve_theme(form_data)
    colorscale = _resolve_colorscale(form_data)
    showscale = _resolve_bool(form_data, "showscale", "show_scale", "showScale", default=True)
    reversescale = _resolve_bool(form_data, "reversescale", "reverse_scale", "reverseScale")
    hoverongaps = _resolve_bool(form_data, "hoverongaps", "hover_on_gaps", "hoverOnGaps")
    aggfunc = _resolve_aggfunc(form_data)

    x_col = _resolve_column(form_data, "x_column", "xColumn")
    y_col = _resolve_column(form_data, "y_column", "yColumn")
    z_col = _resolve_z_column(form_data)

    if not x_col or not y_col or not z_col or len({x_col, y_col, z_col}) < 3:
        return _finish(
            _soft_error("Choose three distinct columns for X, Y, and values."),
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

    for label, col in (("x", x_col), ("y", y_col), ("z", z_col)):
        if col not in df.columns:
            return _finish(
                _soft_error(
                    f'Column not found in data: "{col}"',
                    stats=full_stats,
                    x_column=x_col,
                    y_column=y_col,
                    z_column=z_col,
                    values_column=z_col,
                    theme=theme,
                ),
                f"missing_{label}_column",
            )

    t_plot = time.monotonic()
    try:
        pivot, x_labels, y_labels = _pivot_heatmap(
            df,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
            aggfunc=aggfunc,
        )
        fig = go.Figure(
            data=go.Heatmap(
                z=pivot.to_numpy(dtype=float),
                x=x_labels,
                y=y_labels,
                colorscale=colorscale,
                showscale=showscale,
                reversescale=reversescale,
                hoverongaps=hoverongaps,
            ),
        )
        _apply_layout(fig, theme=theme, title=f"{z_col} by {y_col} × {x_col}")
        plotly_figure = _figure_to_plotly_dict(fig)
    except ValueError as exc:
        return _finish(
            _soft_error(
                str(exc),
                stats=full_stats,
                x_column=x_col,
                y_column=y_col,
                z_column=z_col,
                values_column=z_col,
                theme=theme,
            ),
            "build_validation",
        )
    except Exception:
        logger.exception("[HEATMAP] | plotly build raised")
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
        "x_column": x_col,
        "y_column": y_col,
        "z_column": z_col,
        "values_column": z_col,
        "theme": theme,
        "colorscale": colorscale,
        "showscale": showscale,
        "reversescale": reversescale,
        "hoverongaps": hoverongaps,
        "aggfunc": aggfunc,
    }
    if upstream_stats:
        result["upstream_stats"] = upstream_stats
    return _finish(result, "success")


def _heatmap_form_data_update_context(*, pk, form_data: dict):
    summary = _summarize_form_data(form_data if isinstance(form_data, dict) else {})
    return PlotlyFormDataUpdateContext(
        tag="HEATMAP",
        pk=pk,
        log_start=lambda: logger.info(
            "[HEATMAP] PUT form_data start | pk=%s node_item_id=%s x=%s y=%s z=%s theme=%s",
            pk,
            summary.get("node_item_id"),
            summary.get("x_column"),
            summary.get("y_column"),
            summary.get("z_column"),
            summary.get("theme"),
        ),
    )


register_form_data_hooks("heatmap", _heatmap_form_data_update_context)
