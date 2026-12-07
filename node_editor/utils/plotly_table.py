"""
Shared Plotly table preview for node editor response_data.

Builds dark-themed go.Table figures matching Ruzivoflow node-panel-shared.scss
so the frontend can render plotly_figure via Plotly.js with transparent layout.

Preview slicing (max_rows):
  - 5  → first 5 rows
  - 10 → first 5 + last 5 (no overlap: short frames with len ≤ 10 are shown whole)
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.io.json import to_json_plotly

PREVIEW_MAX_ROWS = 10
VALID_PREVIEW_MAX_ROWS = frozenset({5, 10})
_HEAD_TAIL_HALF = 5

# Ruzivoflow node panel table palette (node-panel-shared.scss)
HEADER_BG = "rgba(30, 41, 59, 0.95)"  # $enp-slate-head
HEADER_TEXT = "#f1f5f9"  # $enp-text-heading
ROW_ODD_BG = "#0f172a"  # $enp-canvas
ROW_EVEN_BG = "rgba(30, 41, 59, 0.32)"  # $enp-slate-32
BODY_TEXT = "#e2e8f0"  # $enp-text
BORDER_COLOR = "rgba(148, 163, 184, 0.2)"  # $enp-border-cell

HEADER_FONT = dict(family="Arial, sans-serif", size=12, color=HEADER_TEXT)
BODY_FONT = dict(family="Arial, sans-serif", size=11, color=BODY_TEXT)
TABLE_LAYOUT_MARGIN = dict(l=8, r=8, t=8, b=8)


def resolve_preview_max_rows(
    form_data: Optional[dict] = None,
    *,
    default: int = PREVIEW_MAX_ROWS,
) -> int:
    """Resolve preview row count from form_data; only 5 or 10 are allowed."""
    if default not in VALID_PREVIEW_MAX_ROWS:
        default = PREVIEW_MAX_ROWS
    if not form_data:
        return default
    raw = form_data.get("preview_max_rows", form_data.get("max_rows", default))
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return default
    if n in VALID_PREVIEW_MAX_ROWS:
        return n
    return default


def cell_to_str(value: Any) -> str:
    """Stringify a cell value for JSON-safe Plotly table cells."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def alternating_row_colors(n_rows: int) -> list[str]:
    """Odd rows use canvas; even rows use slate-32 (preview display order)."""
    return [
        ROW_ODD_BG if i % 2 == 0 else ROW_EVEN_BG
        for i in range(n_rows)
    ]


def preview_dataframe_slice(
    df: pd.DataFrame,
    max_rows: int = PREVIEW_MAX_ROWS,
) -> pd.DataFrame:
    """
    Slice a DataFrame for table preview.

    - max_rows=5  → first 5
    - max_rows=10 → first 5 + last 5 when len(df) > 10
    - len(df) ≤ max_rows → entire frame (avoids head/tail overlap on short frames)
    """
    if max_rows not in VALID_PREVIEW_MAX_ROWS:
        max_rows = PREVIEW_MAX_ROWS
    if df.empty or len(df) <= max_rows:
        return df
    if max_rows == 5:
        return df.head(5)
    # max_rows == 10 and len(df) > 10: head 5 + tail 5, no shared rows
    return pd.concat([df.head(_HEAD_TAIL_HALF), df.tail(_HEAD_TAIL_HALF)])


def dataframe_to_plotly_table(
    df: pd.DataFrame,
    *,
    max_rows: int = PREVIEW_MAX_ROWS,
) -> dict:
    """
    Build JSON-safe {data, layout} Plotly table figure from a DataFrame preview.

    Trace styling uses the dark editor palette; layout backgrounds stay transparent.
    For max_rows=10, shows first 5 and last 5 when the frame is longer than 10.
    """
    if max_rows not in VALID_PREVIEW_MAX_ROWS:
        max_rows = PREVIEW_MAX_ROWS

    preview = preview_dataframe_slice(df, max_rows)
    column_names = [str(c) for c in preview.columns]
    n_rows = len(preview)
    n_cols = len(column_names)

    column_major_cell_values = [
        [cell_to_str(v) for v in preview[col].tolist()]
        for col in preview.columns
    ]
    row_colors = alternating_row_colors(n_rows)

    trace = go.Table(
        type="table",
        header=dict(
            values=[[name] for name in column_names],
            align="left",
            fill=dict(color=HEADER_BG),
            font=HEADER_FONT,
            line=dict(color=BORDER_COLOR, width=1),
        ),
        cells=dict(
            values=column_major_cell_values,
            align="left",
            fill=dict(color=[row_colors for _ in range(n_cols)]),
            font=BODY_FONT,
            line=dict(color=BORDER_COLOR, width=1),
        ),
    )
    fig = go.Figure(data=[trace])
    fig.update_layout(
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=TABLE_LAYOUT_MARGIN,
    )
    return json.loads(to_json_plotly(fig))


def table_preview_payload(
    df: pd.DataFrame,
    form_data: Optional[dict] = None,
    *,
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Common response_data fields for a Plotly table preview.

    Returns plotly_figure, figure alias, preview_max_rows, and max_rows.
    """
    preview_max_rows = max_rows if max_rows in VALID_PREVIEW_MAX_ROWS else resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)
    return {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
    }
