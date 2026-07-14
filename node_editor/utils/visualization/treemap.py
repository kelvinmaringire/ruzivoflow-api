"""
Treemap node: builds Plotly JSON for TreemapNodePanel.vue (Plotly.react).

PUT .../node_item/form_data/<id>/ with labels_column, parents_column, optional
values_column and ids_column, theme, textinfo, branchvalues, pathbar, colorscale,
maxdepth, and input_data.
When ids_column is set, parents_column still stores label references; they are
mapped to parent ids before calling Plotly (Plotly requires parent ids when ids
are supplied).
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

TREEMAP_DEBUG = os.getenv("TREEMAP_DEBUG", "0") == "1"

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

VALID_BRANCHVALUES = frozenset({"remainder", "total"})

VALID_TEXTINFO = frozenset({
    "label",
    "text",
    "value",
    "current path",
    "percent parent",
    "percent entry",
    "percent root",
    "label+value",
    "label+value+percent parent",
    "label+value+percent entry",
    "label+value+percent root",
    "label+value+percent parent+percent entry",
    "label+percent parent",
    "label+percent entry",
    "label+percent root",
    "none",
})

DEFAULT_THEME = "plotly_dark"
DEFAULT_TEXTINFO = "label+value"
DEFAULT_BRANCHVALUES = "remainder"
# Transparent root — Plotly default "lightgrey" (#d3d3d3) breaks white labels on dark themes.
TREEMAP_ROOT_COLOR = "rgba(0,0,0,0)"


def _log_step(step: str, *, level: int = logging.INFO, **extra: Any) -> None:
    """Emit a single-line milestone to the container terminal (docker compose logs)."""
    if level == logging.DEBUG and not TREEMAP_DEBUG:
        return
    parts = ["[TREEMAP]", step]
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


def _resolve_bool(form_data: dict, *keys: str, default: bool = False) -> bool:
    raw = _pick(form_data, *keys, default=default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _resolve_labels_column(form_data: dict) -> Optional[str]:
    return _resolve_optional_str(form_data, "labels_column", "labelsColumn", "label_column", "labelColumn")


def _resolve_parents_column(form_data: dict) -> Optional[str]:
    return _resolve_optional_str(form_data, "parents_column", "parentsColumn", "parent_column", "parentColumn")


def _resolve_values_column(form_data: dict) -> Optional[str]:
    return _resolve_optional_str(
        form_data,
        "values_column",
        "valuesColumn",
        "value_column",
        "valueColumn",
    )


def _resolve_ids_column(form_data: dict) -> Optional[str]:
    return _resolve_optional_str(form_data, "ids_column", "idsColumn", "id_column", "idColumn")


def _resolve_colorscale(form_data: dict) -> Optional[str]:
    raw = _pick(form_data, "colorscale", "color_scale", "colorScale")
    if raw is None:
        return None
    if not isinstance(raw, str):
        return None
    scale = raw.strip()
    return scale or None


def _resolve_textinfo(form_data: dict) -> str:
    raw = _pick(form_data, "textinfo", "text_info", "textInfo", default=DEFAULT_TEXTINFO)
    if not isinstance(raw, str):
        return DEFAULT_TEXTINFO
    info = raw.strip().lower()
    if info in VALID_TEXTINFO:
        return info
    return DEFAULT_TEXTINFO


def _resolve_branchvalues(form_data: dict) -> str:
    raw = _pick(form_data, "branchvalues", "branch_values", "branchValues", default=DEFAULT_BRANCHVALUES)
    if not isinstance(raw, str):
        return DEFAULT_BRANCHVALUES
    val = raw.strip().lower()
    if val in VALID_BRANCHVALUES:
        return val
    return DEFAULT_BRANCHVALUES


def _resolve_maxdepth(form_data: dict) -> Optional[int]:
    raw = _pick(form_data, "maxdepth", "max_depth", "maxDepth")
    if raw is None or raw == "":
        return None
    try:
        depth = int(raw)
    except (TypeError, ValueError):
        return None
    return depth if depth > 0 else None


def _summarize_form_data(form_data: dict) -> dict:
    """Safe summary for logs (no html_table body)."""
    input_data = form_data.get("input_data") or {}
    stats = input_data.get("stats") or {}
    return {
        "node_item_id": _pick(form_data, "node_item_id", "nodeItemId"),
        "labels_column": _resolve_labels_column(form_data),
        "parents_column": _resolve_parents_column(form_data),
        "values_column": _resolve_values_column(form_data),
        "ids_column": _resolve_ids_column(form_data),
        "theme": _resolve_theme(form_data),
        "textinfo": _resolve_textinfo(form_data),
        "branchvalues": _resolve_branchvalues(form_data),
        "pathbar": _resolve_bool(form_data, "pathbar", "path_bar", "pathBar", default=True),
        "colorscale": _resolve_colorscale(form_data),
        "maxdepth": _resolve_maxdepth(form_data),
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
        "parents_column": result.get("parents_column"),
        "values_column": result.get("values_column"),
        "ids_column": result.get("ids_column"),
    }


def _figure_to_plotly_dict(fig) -> dict:
    """JSON-safe {data, layout} for plotly.js."""
    return json.loads(to_json_plotly(fig))


def _normalize_optional_str(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def _normalize_parent(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return text


def _map_parent_labels_to_ids(
    labels: list[str],
    parent_labels: list[str],
    ids: list[str],
) -> tuple[Optional[list[str]], Optional[str]]:
    """
    Plotly treemap requires parents to reference ids when ids are supplied.
    The parents column stores human-readable label references; map them to ids.
    """
    label_to_id: dict[str, str] = {}
    duplicate_parent_labels: set[str] = set()
    for label, node_id in zip(labels, ids):
        if label in label_to_id and label_to_id[label] != node_id:
            duplicate_parent_labels.add(label)
        else:
            label_to_id[label] = node_id

    mapped: list[str] = []
    missing: list[str] = []
    ambiguous: list[str] = []
    for parent_label in parent_labels:
        if not parent_label:
            mapped.append("")
            continue
        if parent_label in duplicate_parent_labels:
            ambiguous.append(parent_label)
            mapped.append("")
            continue
        parent_id = label_to_id.get(parent_label)
        if parent_id is None:
            missing.append(parent_label)
            mapped.append("")
        else:
            mapped.append(parent_id)

    if ambiguous:
        sample = ", ".join(f'"{name}"' for name in sorted(set(ambiguous))[:3])
        return None, (
            f"Ambiguous parent label(s) with ids enabled: {sample}. "
            "Use unique parent labels or reference parent ids directly."
        )
    if missing:
        sample = ", ".join(f'"{name}"' for name in sorted(set(missing))[:5])
        return None, f"Parent label(s) not found in labels column: {sample}."
    return mapped, None


def _chart_title(
    labels_col: str,
    parents_col: str,
    values_col: Optional[str],
) -> str:
    if values_col:
        return f"{labels_col} → {parents_col} · {values_col}"
    return f"{labels_col} → {parents_col}"


def _column_error(
    message: str,
    *,
    full_stats: dict,
    labels_col: str,
    parents_col: str,
    values_col: Optional[str],
    ids_col: Optional[str],
    theme: str,
) -> dict:
    return _soft_error(
        message,
        stats=full_stats,
        labels_column=labels_col,
        parents_column=parents_col,
        values_column=values_col,
        ids_column=ids_col,
        theme=theme,
    )


def init_treemap_from_parent(node_item: NodeItem) -> dict:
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


def treemap(form_data: dict) -> dict:
    """
    Build response_data for the Treemap panel (Generate chart).

    Uses go.Treemap with labels/parents arrays per Plotly docs.
    Soft validation failures return message + plotly_figure: null (no HTTP 4xx).
    """
    t0 = time.monotonic()

    def _finish(result: dict, step: str) -> dict:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        _log_step(
            f"treemap done ({step})",
            elapsed_ms=elapsed_ms,
            **_summarize_response(result),
        )
        if TREEMAP_DEBUG:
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

    _log_step("treemap start", **_summarize_form_data(form_data))

    if _pick(form_data, "node_item_id", "nodeItemId") is None:
        raise ValueError("node_item_id is required.")

    labels_col = _resolve_labels_column(form_data)
    parents_col = _resolve_parents_column(form_data)
    values_col = _resolve_values_column(form_data)
    ids_col = _resolve_ids_column(form_data)
    theme = _resolve_theme(form_data)
    colorscale = _resolve_colorscale(form_data)
    textinfo = _resolve_textinfo(form_data)
    branchvalues = _resolve_branchvalues(form_data)
    pathbar = _resolve_bool(form_data, "pathbar", "path_bar", "pathBar", default=True)
    maxdepth = _resolve_maxdepth(form_data)

    used = {labels_col, parents_col} if labels_col and parents_col else set()
    if (
        not labels_col
        or not parents_col
        or labels_col == parents_col
        or (values_col and values_col in used)
        or (ids_col and ids_col in used)
    ):
        return _finish(
            _soft_error(
                "Choose distinct label and parent columns; optional columns must not duplicate them.",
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

    for label, col in (
        ("labels", labels_col),
        ("parents", parents_col),
        ("values", values_col),
        ("ids", ids_col),
    ):
        if col and col not in df.columns:
            return _finish(
                _column_error(
                    f'Column not found in data: "{col}"',
                    full_stats=full_stats,
                    labels_col=labels_col,
                    parents_col=parents_col,
                    values_col=values_col,
                    ids_col=ids_col,
                    theme=theme,
                ),
                f"missing_{label}_column",
            )

    plot_cols = [labels_col, parents_col]
    if values_col:
        plot_cols.append(values_col)
    if ids_col:
        plot_cols.append(ids_col)

    plot_df = df[plot_cols].copy()
    plot_df["_label"] = plot_df[labels_col].map(_normalize_optional_str)
    plot_df = plot_df.loc[plot_df["_label"].notna()]
    if plot_df.empty:
        return _finish(
            _column_error(
                f'Labels column "{labels_col}" must contain non-empty values.',
                full_stats=full_stats,
                labels_col=labels_col,
                parents_col=parents_col,
                values_col=values_col,
                ids_col=ids_col,
                theme=theme,
            ),
            "empty_labels",
        )

    if values_col:
        plot_df[values_col] = pd.to_numeric(plot_df[values_col], errors="coerce")
        plot_df = plot_df.loc[plot_df[values_col].notna()]
        if plot_df.empty:
            return _finish(
                _column_error(
                    f'Values column "{values_col}" must contain numeric data.',
                    full_stats=full_stats,
                    labels_col=labels_col,
                    parents_col=parents_col,
                    values_col=values_col,
                    ids_col=ids_col,
                    theme=theme,
                ),
                "non_numeric_values",
            )

    labels_list = plot_df["_label"].tolist()
    parents_list = plot_df[parents_col].map(_normalize_parent).tolist()
    values_list = plot_df[values_col].astype(float).tolist() if values_col else None

    ids_list: Optional[list[str]] = None
    if ids_col:
        plot_df["_id"] = plot_df[ids_col].map(_normalize_optional_str)
        missing_ids = plot_df["_id"].isna()
        if missing_ids.any():
            plot_df.loc[missing_ids, "_id"] = plot_df.loc[missing_ids, "_label"]
        ids_list = plot_df["_id"].tolist()
        if len(set(ids_list)) != len(ids_list):
            return _finish(
                _column_error(
                    f'IDs column "{ids_col}" must contain unique values.',
                    full_stats=full_stats,
                    labels_col=labels_col,
                    parents_col=parents_col,
                    values_col=values_col,
                    ids_col=ids_col,
                    theme=theme,
                ),
                "duplicate_ids",
            )

        mapped_parents, parent_map_err = _map_parent_labels_to_ids(
            labels_list,
            parents_list,
            ids_list,
        )
        if parent_map_err is not None:
            return _finish(
                _column_error(
                    parent_map_err,
                    full_stats=full_stats,
                    labels_col=labels_col,
                    parents_col=parents_col,
                    values_col=values_col,
                    ids_col=ids_col,
                    theme=theme,
                ),
                "parent_id_map",
            )
        parents_list = mapped_parents

    t_plot = time.monotonic()
    try:
        treemap_kwargs: dict[str, Any] = {
            "labels": labels_list,
            "parents": parents_list,
            "branchvalues": branchvalues,
            "textinfo": textinfo,
            "root_color": TREEMAP_ROOT_COLOR,
            "pathbar": {"visible": pathbar},
        }
        if values_list is not None:
            treemap_kwargs["values"] = values_list
        if ids_list is not None:
            treemap_kwargs["ids"] = ids_list
        if colorscale and values_list is not None:
            treemap_kwargs["marker"] = {"colorscale": colorscale}
        if maxdepth is not None:
            treemap_kwargs["maxdepth"] = maxdepth

        fig = go.Figure(go.Treemap(**treemap_kwargs))

        layout_kwargs: dict[str, Any] = {
            "title": _chart_title(labels_col, parents_col, values_col),
            "autosize": True,
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "margin": dict(t=50, l=25, r=25, b=25),
        }
        if theme == "none":
            fig.update_layout(**layout_kwargs)
        else:
            fig.update_layout(template=theme, **layout_kwargs)

        plotly_figure = _figure_to_plotly_dict(fig)
    except Exception:
        logger.exception("[TREEMAP] | plotly build raised")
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
        "labels_column": labels_col,
        "parents_column": parents_col,
        "theme": theme,
        "textinfo": textinfo,
        "branchvalues": branchvalues,
        "pathbar": pathbar,
    }
    if values_col:
        result["values_column"] = values_col
    if ids_col:
        result["ids_column"] = ids_col
    if colorscale:
        result["colorscale"] = colorscale
    if maxdepth is not None:
        result["maxdepth"] = maxdepth
    if upstream_stats:
        result["upstream_stats"] = upstream_stats
    return _finish(result, "success")


def _treemap_form_data_update_context(*, pk, form_data: dict):
    summary = _summarize_form_data(form_data if isinstance(form_data, dict) else {})
    return PlotlyFormDataUpdateContext(
        tag="TREEMAP",
        pk=pk,
        log_start=lambda: logger.info(
            "[TREEMAP] PUT form_data start | pk=%s node_item_id=%s labels=%s parents=%s theme=%s",
            pk,
            summary.get("node_item_id"),
            summary.get("labels_column"),
            summary.get("parents_column"),
            summary.get("theme"),
        ),
    )


register_form_data_hooks("treemap", _treemap_form_data_update_context)
