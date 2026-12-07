"""
Turn a stored Plotly figure into a print-ready PNG.

Chart nodes save their figure as Plotly JSON in ``response_data.plotly_figure``
(``{"data": [...], "layout": {...}}``) — the same payload Plotly.js renders on
the canvas. The report renders that figure **through Plotly itself** (Kaleido),
so the chart in the document is the chart the user built: same trace types,
same layout, same library, no reinterpretation.

Kaleido version. Plotly 6 prefers Kaleido >= 1.0, which drives a real Chrome
install — and Chrome will not start on this slim image without a stack of X
and graphics libraries. Kaleido 0.2.1 renders standalone with no browser and
works with the installed Plotly, so that is what is pinned. It emits a
deprecation warning, which is suppressed at the call site.

Theme. The saved figures are themed for the dark canvas (``plotly_dark``,
transparent paper); reproducing that on paper gives washed-out charts on white
and burns ink. So the figure is re-themed to the light print template in
theme.py before export — still Plotly drawing the chart, just dressed for the
page. Pass ``chart_theme="canvas"`` to export it exactly as it appears on the
canvas instead.

Fallback. If Kaleido is missing or the export fails, a matplotlib re-draw
covers the trace types this app's own nodes emit. It exists so a broken or
upgraded Kaleido degrades the charts rather than failing the report; the
Plotly path is the one that normally runs.
"""
from __future__ import annotations

import io
import logging
import warnings
from typing import Any, Dict, List, Optional, Sequence

from node_editor.utils.reporting import theme

logger = logging.getLogger(__name__)

#: Trace types the matplotlib FALLBACK can draw. The Plotly path handles
#: whatever Plotly itself can render, so this list does not constrain it.
SUPPORTED_TRACE_TYPES = frozenset(
    {"bar", "scatter", "scattergl", "line", "pie", "box", "heatmap", "treemap", "histogram"}
)

#: Traces that are data rather than a picture — a go.Table preview is printed
#: by the document as a real table, not embedded as an image of one.
NON_DRAWABLE_TRACE_TYPES = frozenset({"table"})

#: Beyond this many categories a bar/pie chart is unreadable at page width, so
#: the tail is grouped rather than drawn as a hairline-thin smear.
_MAX_CATEGORIES = 24


def _pyplot():
    """Import matplotlib with the headless backend fixed before pyplot loads."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _text_of(value: Any) -> str:
    """Plotly titles are either a bare string or ``{"text": ...}``."""
    if isinstance(value, dict):
        return str(value.get("text") or "")
    return str(value or "")


def figure_title(figure: Optional[Dict[str, Any]]) -> str:
    if not isinstance(figure, dict):
        return ""
    return _text_of((figure.get("layout") or {}).get("title")).strip()


def _axis_titles(layout: Dict[str, Any]) -> tuple:
    x = _text_of((layout.get("xaxis") or {}).get("title")).strip()
    y = _text_of((layout.get("yaxis") or {}).get("title")).strip()
    return x, y


def _drawable_traces(figure: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Traces worth drawing — table traces are data, not a picture."""
    if not isinstance(figure, dict):
        return []
    traces = figure.get("data")
    if not isinstance(traces, list):
        return []
    return [
        t
        for t in traces
        if isinstance(t, dict)
        and str(t.get("type") or "scatter") not in NON_DRAWABLE_TRACE_TYPES
    ]


def _matplotlib_traces(figure: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The subset of traces the fallback renderer knows how to draw."""
    return [
        t
        for t in _drawable_traces(figure)
        if str(t.get("type") or "scatter") in SUPPORTED_TRACE_TYPES
    ]


def can_render(figure: Optional[Dict[str, Any]]) -> bool:
    return bool(_drawable_traces(figure))


def decode_plotly_array(value: Any) -> Any:
    """
    Decode Plotly's binary array encoding back into Python values.

    Since Plotly 6, ``to_json_plotly`` serializes numeric arrays as
    ``{"dtype": "f8", "bdata": "<base64>"}`` (with an optional ``"shape"`` for
    2-D data such as a heatmap's z) instead of a JSON list. Plotly.js decodes
    that in the browser, so the canvas looks right — but anything reading the
    saved figure server-side sees a dict where it expected numbers, which is a
    silent failure: charts render with axes and no data.

    Returns the value untouched when it isn't an encoded array.
    """
    if not isinstance(value, dict) or "bdata" not in value:
        return value

    import base64

    import numpy as np

    try:
        raw = base64.b64decode(value["bdata"])
        array = np.frombuffer(raw, dtype=np.dtype(str(value.get("dtype") or "f8")))
        shape = value.get("shape")
        if shape:
            dims = tuple(int(part) for part in str(shape).replace(" ", "").split(",") if part)
            if dims:
                array = array.reshape(dims)
        return array.tolist()
    except Exception:
        logger.warning("Could not decode a Plotly binary array (dtype=%s)", value.get("dtype"))
        return []


def _as_list(value: Any) -> List[Any]:
    value = decode_plotly_array(value)
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _truncate_categories(labels: Sequence[Any], values: Sequence[Any]) -> tuple:
    """Keep the largest categories and fold the rest into one "Other" bar."""
    if len(labels) <= _MAX_CATEGORIES:
        return list(labels), list(values)
    numeric = []
    for v in values:
        try:
            numeric.append(float(v))
        except (TypeError, ValueError):
            numeric.append(0.0)
    ranked = sorted(range(len(labels)), key=lambda i: numeric[i], reverse=True)
    keep = sorted(ranked[: _MAX_CATEGORIES - 1])
    rest = [i for i in range(len(labels)) if i not in set(keep)]
    out_labels = [str(labels[i]) for i in keep] + [f"Other ({len(rest)})"]
    out_values = [numeric[i] for i in keep] + [sum(numeric[i] for i in rest)]
    return out_labels, out_values


def _style_axes(ax, *, x_title: str, y_title: str, title: str) -> None:
    ax.set_facecolor(theme.PAPER)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(theme.INK_FAINT)
    ax.tick_params(colors=theme.INK_SOFT, labelsize=8)
    ax.grid(True, axis="y", color=theme.PAPER_ALT, linewidth=0.8)
    ax.set_axisbelow(True)
    if x_title:
        ax.set_xlabel(x_title, color=theme.INK_SOFT, fontsize=9)
    if y_title:
        ax.set_ylabel(y_title, color=theme.INK_SOFT, fontsize=9)
    if title:
        ax.set_title(title, color=theme.INK, fontsize=11, loc="left", pad=10)


def _rotate_if_crowded(ax, labels: Sequence[Any]) -> None:
    longest = max((len(str(v)) for v in labels), default=0)
    if len(labels) > 8 or longest > 10:
        for label in ax.get_xticklabels():
            label.set_rotation(38)
            label.set_horizontalalignment("right")


def _draw_bar(ax, traces, layout) -> None:
    import numpy as np

    grouped = [t for t in traces if str(t.get("type")) in ("bar", "histogram")]
    n = len(grouped)
    all_labels: List[str] = []
    for idx, trace in enumerate(grouped):
        horizontal = str(trace.get("orientation") or "v") == "h"
        cats = _as_list(trace.get("y") if horizontal else trace.get("x"))
        vals = _as_list(trace.get("x") if horizontal else trace.get("y"))
        if not cats or not vals:
            continue
        cats, vals = _truncate_categories(cats, vals)
        labels = [str(c) for c in cats]
        if not all_labels:
            all_labels = labels
        positions = np.arange(len(labels))
        width = 0.8 / max(n, 1)
        offset = (idx - (n - 1) / 2) * width
        name = str(trace.get("name") or "")
        if horizontal:
            ax.barh(
                positions + offset, vals, height=width,
                color=theme.series_color(idx), label=name or None,
            )
            ax.set_yticks(positions, labels)
        else:
            ax.bar(
                positions + offset, vals, width=width,
                color=theme.series_color(idx), label=name or None,
            )
            ax.set_xticks(positions, labels)
            _rotate_if_crowded(ax, labels)
    if n > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=theme.INK_SOFT)


def _draw_scatter(ax, traces, layout) -> None:
    for idx, trace in enumerate(traces):
        x = _as_list(trace.get("x"))
        y = _as_list(trace.get("y"))
        if not x or not y:
            continue
        mode = str(trace.get("mode") or "lines")
        name = str(trace.get("name") or "")
        color = theme.series_color(idx)
        labels = [str(v) for v in x]
        # Categorical x values have to be plotted against indices or
        # matplotlib will try to parse them as numbers.
        numeric_x = _numeric_or_none(x)
        xs = numeric_x if numeric_x is not None else list(range(len(x)))
        if "lines" in mode:
            ax.plot(
                xs, y, color=color, linewidth=1.8, label=name or None,
                marker="o" if "markers" in mode else None, markersize=3.5,
            )
        else:
            ax.scatter(xs, y, color=color, s=18, alpha=0.85, label=name or None)
        if numeric_x is None:
            step = max(1, len(labels) // 12)
            ticks = list(range(0, len(labels), step))
            ax.set_xticks(ticks, [labels[i] for i in ticks])
            _rotate_if_crowded(ax, [labels[i] for i in ticks])
    if len([t for t in traces if t.get("name")]) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=theme.INK_SOFT)


def _numeric_or_none(values: Sequence[Any]) -> Optional[List[float]]:
    out: List[float] = []
    for v in values:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            return None
    return out


def _draw_pie(ax, traces, layout) -> None:
    trace = traces[0]
    labels = [str(v) for v in _as_list(trace.get("labels"))]
    values = _as_list(trace.get("values"))
    if not labels or not values:
        return
    labels, values = _truncate_categories(labels, values)
    colors = [theme.series_color(i) for i in range(len(labels))]
    wedges, _texts, autotexts = ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        textprops={"color": theme.INK, "fontsize": 8},
        wedgeprops={"edgecolor": theme.PAPER, "linewidth": 1.2},
    )
    for t in autotexts:
        t.set_color(theme.PAPER)
        t.set_fontsize(7.5)
    ax.axis("equal")


def _draw_box(ax, traces, layout) -> None:
    datasets: List[List[float]] = []
    labels: List[str] = []
    for idx, trace in enumerate(traces):
        values = _numeric_or_none(_as_list(trace.get("y"))) or []
        if not values:
            continue
        datasets.append(values)
        labels.append(str(trace.get("name") or f"series {idx + 1}"))
    if not datasets:
        return
    bp = ax.boxplot(datasets, tick_labels=labels, patch_artist=True, widths=0.55)
    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor(theme.series_color(idx))
        box.set_alpha(0.65)
        box.set_edgecolor(theme.INK_SOFT)
    for part in ("whiskers", "caps", "medians"):
        for artist in bp[part]:
            artist.set_color(theme.INK_SOFT)
    _rotate_if_crowded(ax, labels)


def _draw_heatmap(ax, traces, layout) -> None:
    import numpy as np

    trace = traces[0]
    z = decode_plotly_array(trace.get("z"))
    if not isinstance(z, list) or not z:
        return
    matrix = np.array(
        [[_safe_float(v) for v in row] if isinstance(row, list) else [_safe_float(row)] for row in z],
        dtype=float,
    )
    image = ax.imshow(matrix, cmap=theme.SEQUENTIAL, aspect="auto", origin="lower")
    x_labels = [str(v) for v in _as_list(trace.get("x"))]
    y_labels = [str(v) for v in _as_list(trace.get("y"))]
    if x_labels and len(x_labels) == matrix.shape[1]:
        ax.set_xticks(range(len(x_labels)), x_labels)
        _rotate_if_crowded(ax, x_labels)
    if y_labels and len(y_labels) == matrix.shape[0]:
        ax.set_yticks(range(len(y_labels)), y_labels)
    ax.grid(False)
    bar = ax.figure.colorbar(image, ax=ax, shrink=0.85)
    bar.ax.tick_params(colors=theme.INK_SOFT, labelsize=8)


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result


def _draw_treemap(ax, traces, layout) -> None:
    """
    Squarified treemap of the leaf nodes.

    matplotlib has no treemap primitive, so this lays out rectangles directly.
    Only leaves are drawn (a row whose label is nobody's parent): plotly nests
    parents behind their children, which cannot be shown in a flat rectangle
    pack without hiding the values the chart exists to compare.
    """
    trace = traces[0]
    labels = [str(v) for v in _as_list(trace.get("labels"))]
    parents = [str(v) for v in _as_list(trace.get("parents"))]
    values = _numeric_or_none(_as_list(trace.get("values"))) or []
    if not labels or not values or len(labels) != len(values):
        return

    parent_set = {p for p in parents if p}
    leaves = [
        (labels[i], values[i])
        for i in range(len(labels))
        if labels[i] not in parent_set and values[i] > 0
    ]
    if not leaves:
        leaves = [(labels[i], values[i]) for i in range(len(labels)) if values[i] > 0]
    if not leaves:
        return
    leaves.sort(key=lambda item: item[1], reverse=True)
    if len(leaves) > _MAX_CATEGORIES:
        head = leaves[: _MAX_CATEGORIES - 1]
        tail_total = sum(v for _, v in leaves[_MAX_CATEGORIES - 1:])
        leaves = head + [(f"Other ({len(leaves) - len(head)})", tail_total)]

    # Each tile takes its share of what is LEFT of the rectangle, against the
    # total still to be placed — not its share of the original total. Slicing
    # by the original share off a shrinking rectangle makes every later tile
    # too small and the last one far too big, so the areas stop encoding the
    # values at all (which is the only thing a treemap is for).
    remaining_total = sum(v for _, v in leaves)
    x, y, width, height = 0.0, 0.0, 1.0, 1.0
    for idx, (label, value) in enumerate(leaves):
        last = idx == len(leaves) - 1
        share = (value / remaining_total) if remaining_total else 0.0
        # Split along the long edge so tiles stay close to square and stay
        # comparable by eye.
        if width >= height:
            slice_w = width if last else width * share
            rect = (x, y, slice_w, height)
            x += slice_w
            width -= slice_w
        else:
            slice_h = height if last else height * share
            rect = (x, y, width, slice_h)
            y += slice_h
            height -= slice_h
        remaining_total -= value
        _draw_treemap_tile(ax, rect, label, value, theme.series_color(idx))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_treemap_tile(ax, rect, label: str, value: float, color: str) -> None:
    from matplotlib.patches import Rectangle

    rx, ry, rw, rh = rect
    ax.add_patch(
        Rectangle((rx, ry), rw, rh, facecolor=color, edgecolor=theme.PAPER, linewidth=1.5, alpha=0.9)
    )
    # Only label a tile big enough to hold the text without overlapping its
    # neighbours — a treemap of many small leaves is otherwise unreadable.
    if rw > 0.08 and rh > 0.08:
        ax.text(
            rx + rw / 2, ry + rh / 2,
            f"{label}\n{value:,.0f}",
            ha="center", va="center", color=theme.PAPER, fontsize=8, linespacing=1.3,
        )


_DRAWERS = {
    "bar": _draw_bar,
    "histogram": _draw_bar,
    "scatter": _draw_scatter,
    "scattergl": _draw_scatter,
    "line": _draw_scatter,
    "pie": _draw_pie,
    "box": _draw_box,
    "heatmap": _draw_heatmap,
    "treemap": _draw_treemap,
}


def _apply_print_theme(fig) -> None:
    """Dress a canvas figure for paper without changing what it plots."""
    fig.update_layout(**theme.PLOTLY_PRINT_LAYOUT)
    # plotly_dark leaves explicit light axis/tick colours on the figure that
    # survive a template swap and would be invisible on white.
    fig.update_xaxes(
        color=theme.INK_SOFT, gridcolor=theme.PAPER_ALT, linecolor=theme.INK_FAINT,
        zerolinecolor=theme.PAPER_ALT, title_font_color=theme.INK_SOFT,
    )
    fig.update_yaxes(
        color=theme.INK_SOFT, gridcolor=theme.PAPER_ALT, linecolor=theme.INK_FAINT,
        zerolinecolor=theme.PAPER_ALT, title_font_color=theme.INK_SOFT,
    )


def _render_with_plotly(figure: Dict[str, Any], *, chart_theme: str) -> Optional[bytes]:
    """
    Export the figure through Plotly/Kaleido — the chart the user actually built.

    Returns None (rather than raising) when Kaleido is absent or the export
    fails, so the caller can fall back.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    try:
        fig = go.Figure(figure)
        if chart_theme != "canvas":
            _apply_print_theme(fig)
        with warnings.catch_warnings():
            # Kaleido 0.2.1 warns on import that it is deprecated; the pin is
            # deliberate (see the module docstring) and the warning is noise
            # on every single chart in every report.
            warnings.simplefilter("ignore", DeprecationWarning)
            return fig.to_image(
                format="png",
                width=theme.CHART_WIDTH_PX,
                height=theme.CHART_HEIGHT_PX,
                scale=1,
            )
    except Exception as exc:
        logger.warning("Plotly chart export failed (%s); falling back to matplotlib", exc)
        return None


def _render_with_matplotlib(figure: Dict[str, Any]) -> Optional[bytes]:
    """Fallback re-draw for the trace types this app's own nodes emit."""
    traces = _matplotlib_traces(figure)
    if not traces:
        return None

    primary = str(traces[0].get("type") or "scatter")
    drawer = _DRAWERS.get(primary)
    if drawer is None:
        return None

    layout = figure.get("layout") or {}
    x_title, y_title = _axis_titles(layout)

    plt = _pyplot()
    fig, ax = plt.subplots(
        figsize=(theme.CHART_WIDTH_IN, theme.CHART_HEIGHT_IN), dpi=theme.CHART_DPI
    )
    try:
        fig.patch.set_facecolor(theme.PAPER)
        # The figure's own title is rendered as a caption by the document, so
        # it is deliberately not repeated inside the image.
        _style_axes(ax, x_title=x_title, y_title=y_title, title="")
        if primary in ("pie", "treemap"):
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.grid(False)
        drawer(ax, traces, layout)
        fig.tight_layout(pad=0.6)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", facecolor=theme.PAPER, bbox_inches="tight")
        buffer.seek(0)
        return buffer.read()
    except Exception:
        logger.exception("Report chart fallback failed for trace type %s", primary)
        return None
    finally:
        plt.close(fig)


def render_figure_png(
    figure: Optional[Dict[str, Any]], *, chart_theme: str = "print"
) -> Optional[bytes]:
    """
    PNG bytes for a stored Plotly figure, or None when it holds nothing
    drawable (no traces, or only a table trace).

    Rendered by Plotly so the chart in the document is the chart on the
    canvas. ``chart_theme="canvas"`` keeps the editor's dark styling instead
    of re-theming for paper.

    Never raises: a report that loses one chart is worth far more than a
    report that fails to generate, so every failure path returns None and the
    caller tabulates the figure's numbers instead.
    """
    if not _drawable_traces(figure):
        return None

    png = _render_with_plotly(figure, chart_theme=chart_theme)
    if png:
        return png
    return _render_with_matplotlib(figure)


def figure_as_table(figure: Optional[Dict[str, Any]], *, max_rows: int = 12) -> Optional[dict]:
    """
    The numbers behind a figure as ``{"columns": [...], "rows": [[...]]}``.

    Used two ways: as the fallback when a figure can't be drawn, and to print
    the values under a pie/treemap where reading them off the picture is
    guesswork.
    """
    traces = _drawable_traces(figure)
    if not traces:
        return None
    trace = traces[0]
    ttype = str(trace.get("type") or "scatter")

    if ttype in ("pie", "treemap"):
        labels = [str(v) for v in _as_list(trace.get("labels"))]
        values = _as_list(trace.get("values"))
        columns = ["Category", "Value"]
    else:
        horizontal = str(trace.get("orientation") or "v") == "h"
        labels = [str(v) for v in _as_list(trace.get("y") if horizontal else trace.get("x"))]
        values = _as_list(trace.get("x") if horizontal else trace.get("y"))
        layout = figure.get("layout") or {}
        x_title, y_title = _axis_titles(layout)
        columns = [x_title or "X", y_title or "Y"]

    if not labels or not values:
        return None

    pairs = list(zip(labels, values))[:max_rows]
    return {
        "columns": columns,
        "rows": [[label, _format_cell(value)] for label, value in pairs],
        "truncated": len(labels) > max_rows,
        "total_rows": len(labels),
    }


def _format_cell(value: Any) -> str:
    """
    Thousands-separated, with decimals only where they carry information.

    A significant-figures format (``.4g``) is wrong here: it renders 1200.5 as
    1201 and 760.75 as 760.8, so two values in the same column round to
    different precisions and a reader cannot compare them.
    """
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return "" if value is None else str(value)
