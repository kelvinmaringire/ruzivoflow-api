"""
Bar chart node: builds Plotly output for BarChart.vue (Plotly.react).

On ``PUT .../node_item/form_data/<id>/``, ``formData`` should include ``x_column`` and
``y_column`` (same pattern as Filter / Select columns). The reader loads the upstream
parquet, aggregates, and returns ``response_data`` suitable for the chart.

Primary payload: ``plotly_figure`` — ``{"data": [...], "layout": {...}}`` (from
``json.loads(fig.to_json())``). When the figure is a single bar trace, we also set
``x``, ``y``, ``labels``, and ``values`` so the component can fall back without
parsing traces.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from wagtail.documents.models import Document

from node_editor.models import NodeItem


def init_bar_chart_from_parent(node_item: NodeItem) -> dict:
    """On connection: same as filter — copy parent parquet and expose column preview."""
    from node_editor.utils.filter import init_filter_from_parent

    return init_filter_from_parent(node_item)


def _resolve_parquet_file_id(node_item: NodeItem) -> int | None:
    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        pid = parent_response.get("parquet_file_id")
        if pid is not None:
            return pid
    own = node_item.response_data or {}
    return own.get("parquet_file_id")


def _load_df(node_item: NodeItem) -> pd.DataFrame:
    parquet_file_id = _resolve_parquet_file_id(node_item)
    if parquet_file_id is None:
        raise ValueError(
            "No input data. Connect this node upstream, run the data node, then configure the chart."
        )
    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _apply_dark_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#1e1e1e",
        plot_bgcolor="#252526",
        font=dict(color="#e0e0e0"),
        legend=dict(font=dict(color="#e0e0e0"), bgcolor="rgba(0,0,0,0)"),
        title=dict(font=dict(color="#e0e0e0")),
        autosize=True,
        margin=dict(l=50, r=24, t=48, b=48),
    )
    fig.update_xaxes(
        gridcolor="#3c3c3c",
        zerolinecolor="#5a5a5a",
        color="#e0e0e0",
    )
    fig.update_yaxes(
        gridcolor="#3c3c3c",
        zerolinecolor="#5a5a5a",
        color="#e0e0e0",
    )
    return fig


def _figure_from_plotly_payload(raw: Any) -> go.Figure:
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("plotly_figure must be an object or a JSON string.")
    if raw.get("data") is None:
        raise ValueError("plotly_figure must include a data array.")
    return pio.from_json(json.dumps(raw))


def _simple_xy_from_plotly_figure(plotly_figure: dict) -> tuple[list[Any], list[Any]] | None:
    """If exactly one bar trace, return (x, y) for simple chart fallbacks."""
    data = plotly_figure.get("data") or []
    if len(data) != 1:
        return None
    tr = data[0]
    if tr.get("type") != "bar":
        return None
    x = tr.get("x")
    y = tr.get("y")
    if x is None or y is None:
        return None
    return (list(x), list(y))


def _attach_simple_series(out: dict, plotly_figure: dict) -> dict:
    pair = _simple_xy_from_plotly_figure(plotly_figure)
    if pair is None:
        return out
    xs, ys = pair
    out["x"] = xs
    out["y"] = ys
    out["labels"] = ["" if v is None else str(v) for v in xs]
    out["values"] = list(ys)
    return out


def _apply_aggfunc_gb(gb: Any, aggfunc: str) -> pd.Series:
    func = (aggfunc or "sum").strip().lower()
    if func == "sum":
        return gb.sum()
    if func in ("mean", "avg", "average"):
        return gb.mean()
    if func == "median":
        return gb.median()
    if func == "min":
        return gb.min()
    if func == "max":
        return gb.max()
    if func in ("count", "size"):
        return gb.count()
    if func in ("first", "none", "raw"):
        return gb.first()
    raise ValueError(
        f'Unsupported aggfunc "{aggfunc}". Use sum, mean, median, min, max, count, or first.'
    )


def _bar_df_from_columns(
    df: pd.DataFrame, x_col: str, y_col: str, color_col: str | None, aggfunc: str
) -> pd.DataFrame:
    has_color = bool(
        color_col and color_col in df.columns and color_col not in (x_col, y_col)
    )
    cols = [x_col, y_col]
    if has_color:
        cols.append(str(color_col))
    sub = df[cols].copy()
    gcols: list[str] = [x_col, str(color_col)] if has_color else [x_col]
    gb = sub.groupby(gcols, observed=True, dropna=False)[y_col]
    out = _apply_aggfunc_gb(gb, aggfunc).reset_index()
    return out


def _merge_response(
    node_item: NodeItem,
    plotly_figure: dict,
    *,
    html_table: str,
    stats: dict,
    attach_simple_xy: bool = True,
) -> dict:
    base = node_item.response_data or {}
    out: dict = {
        "plotly_figure": plotly_figure,
        "html_table": html_table,
        "stats": stats,
    }
    for key in ("parquet_file_id", "parquet_file_url", "parquet_file_title"):
        if base.get(key) is not None:
            out[key] = base[key]
    if attach_simple_xy:
        _attach_simple_series(out, plotly_figure)
    return out


def bar_chart(form_data: dict) -> dict:
    """
    Build ``response_data`` for BarChart after Apply (form PUT).

    Modes (first match wins):

    1. **plotly_figure** / **figure** / **plotly** — full figure dict or JSON string.
    2. **x** + **y** — parallel arrays; one ``go.Bar`` trace.
    3. **x_column** + **y_column** — upstream parquet (same wiring as Filter). Accepts
       camelCase **xColumn** / **yColumn** and **nodeItemId** as aliases.
    """
    node_item_id = form_data.get("node_item_id") or form_data.get("nodeItemId")
    try:
        node_item = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.") from None

    try:
        # --- Mode 1: full figure from client / Python ---
        raw_fig = (
            form_data.get("plotly_figure")
            or form_data.get("figure")
            or form_data.get("plotly")
        )
        if raw_fig is not None and raw_fig != "":
            fig = _figure_from_plotly_payload(raw_fig)
            _apply_dark_theme(fig)
            plotly_figure = json.loads(fig.to_json())
            base = node_item.response_data or {}
            stats = dict(base.get("stats") or {})
            stats["mode"] = "plotly_figure"
            return _merge_response(
                node_item,
                plotly_figure,
                html_table=base.get("html_table") or "",
                stats=stats,
                attach_simple_xy=True,
            )

        # --- Mode 2: raw x / y arrays ---
        x_raw = form_data.get("x")
        y_raw = form_data.get("y")
        if x_raw is not None and y_raw is not None:
            if not isinstance(x_raw, (list, tuple)) or not isinstance(y_raw, (list, tuple)):
                raise ValueError("x and y must be arrays when plotly_figure is not sent.")
            if len(x_raw) != len(y_raw):
                raise ValueError("x and y must have the same length.")
            fig = go.Figure(data=[go.Bar(x=list(x_raw), y=list(y_raw), type="bar")])
            title = form_data.get("title")
            if title:
                fig.update_layout(title=str(title))
            _apply_dark_theme(fig)
            plotly_figure = json.loads(fig.to_json())
            stats = {"rows": len(x_raw), "columns": 2, "mode": "x_y_arrays"}
            return _merge_response(
                node_item,
                plotly_figure,
                html_table="",
                stats=stats,
                attach_simple_xy=True,
            )

        # --- Mode 3: columns from parquet ---
        x_col = form_data.get("x_column") or form_data.get("xColumn")
        y_col = form_data.get("y_column") or form_data.get("yColumn")
        if not x_col or not y_col:
            raise ValueError(
                "Provide plotly_figure, or x and y arrays, or x_column and y_column with upstream data."
            )

        df = _load_df(node_item)
        if x_col not in df.columns or y_col not in df.columns:
            raise ValueError(f"Columns not found in data: {x_col!r}, {y_col!r}")

        color_col = form_data.get("color_column") or form_data.get("colorColumn")
        orientation = (form_data.get("orientation") or "v").strip().lower()
        barmode = (form_data.get("barmode") or "relative").strip().lower()
        aggfunc = form_data.get("aggfunc", "sum")
        title = form_data.get("title")

        plot_agg = _bar_df_from_columns(df, x_col, y_col, color_col, str(aggfunc))
        orient_kw = "h" if orientation == "h" else "v"
        valid_barmodes = ("group", "stack", "relative", "overlay")
        bm = barmode if barmode in valid_barmodes else "relative"

        if color_col and color_col in plot_agg.columns:
            fig = px.bar(
                plot_agg,
                x=x_col,
                y=y_col,
                color=color_col,
                orientation=orient_kw,
                barmode=bm,
            )
        else:
            fig = px.bar(plot_agg, x=x_col, y=y_col, orientation=orient_kw)

        if title:
            fig.update_layout(title=str(title))
        _apply_dark_theme(fig)
        plotly_figure = json.loads(fig.to_json())

        stats = {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "mode": "dataframe_columns",
            "points_after_agg": len(plot_agg),
        }
        # Multi-trace (e.g. color) — only Plotly dict is representative; skip x/y fallbacks.
        attach_xy = not (color_col and color_col in plot_agg.columns)
        return _merge_response(
            node_item,
            plotly_figure,
            html_table=df.head().to_html(index=False),
            stats=stats,
            attach_simple_xy=attach_xy,
        )

    except Document.DoesNotExist:
        raise ValueError("Parquet document not found. Reconnect or re-run the upstream node.") from None
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Bar chart error: {e}") from e
