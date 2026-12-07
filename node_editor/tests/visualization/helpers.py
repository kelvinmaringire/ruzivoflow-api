"""
Shared fixtures for the visualization node tests.

The chart nodes only reach the database through `NodeItem.objects.get` (bar
chart) and through `_load_input_dataframe`, so both are stubbed here and the
whole suite runs as SimpleTestCase — no Postgres, no parquet documents.
"""
import base64
from unittest import mock

import numpy as np

from node_editor.utils.visualization import (
    bar_chart as bar_chart_module,
    box_plot as box_plot_module,
    heatmap as heatmap_module,
    line_chart as line_chart_module,
    pie_chart as pie_chart_module,
    scatter_plot as scatter_plot_module,
    time_series as time_series_module,
    treemap as treemap_module,
)

#: (name, module) for every chart node, so contracts they share can be pinned once.
CHART_MODULES = (
    ("bar_chart", bar_chart_module),
    ("box_plot", box_plot_module),
    ("heatmap", heatmap_module),
    ("line_chart", line_chart_module),
    ("pie_chart", pie_chart_module),
    ("scatter_plot", scatter_plot_module),
    ("time_series", time_series_module),
    ("treemap", treemap_module),
)

#: (name, init_from_parent) for every chart node.
INIT_FUNCTIONS = (
    ("bar_chart", bar_chart_module.init_bar_chart_from_parent),
    ("box_plot", box_plot_module.init_box_plot_from_parent),
    ("heatmap", heatmap_module.init_heatmap_from_parent),
    ("line_chart", line_chart_module.init_line_chart_from_parent),
    ("pie_chart", pie_chart_module.init_pie_chart_from_parent),
    ("scatter_plot", scatter_plot_module.init_scatter_plot_from_parent),
    ("time_series", time_series_module.init_time_series_from_parent),
    ("treemap", treemap_module.init_treemap_from_parent),
)


class FakeParent:
    def __init__(self, response_data):
        self.response_data = response_data


class FakeNodeItem:
    """
    Stands in for a saved NodeItem.

    `init_*_from_parent` only reads the node's own identifiers and the parent's
    `response_data`, so nothing here needs to be a real model instance.
    """

    def __init__(self, parent_response_data=None, *, has_parent=True, node_id=1):
        self.id = node_id
        self.html_id = "viz1"
        self.parent = FakeParent(parent_response_data) if has_parent else None
        self.parent_id = 2 if has_parent else None


def parent_response(*, column_names=None, rows=None, columns=None, parquet_file_id=None):
    """Build the `response_data` an upstream node leaves behind after a run."""
    stats = {}
    if column_names is not None:
        stats["column_names"] = list(column_names)
    if rows is not None:
        stats["rows"] = rows
    if columns is not None:
        stats["columns"] = columns

    response = {"stats": stats}
    if parquet_file_id is not None:
        response["parquet_file_id"] = parquet_file_id
    return response


def patch_input(module, df=None, err=None):
    """Make the node's upstream loader return `(df, err)` instead of reading parquet."""
    return mock.patch.object(module, "_load_input_dataframe", return_value=(df, err))


def traces(result):
    """The Plotly traces in a node result, or [] when it produced no figure."""
    figure = result.get("plotly_figure")
    if not isinstance(figure, dict):
        return []
    return figure.get("data", [])


def trace_values(trace, key):
    """
    Read one axis off a serialized trace.

    Plotly encodes numeric arrays as `{"dtype": ..., "bdata": <base64>}` rather
    than JSON number lists, so a test that wants the values back has to decode
    them; string arrays come through as plain lists.
    """
    raw = trace.get(key)
    if raw is None:
        return []
    if isinstance(raw, dict) and "bdata" in raw:
        decoded = np.frombuffer(base64.b64decode(raw["bdata"]), dtype=np.dtype(raw["dtype"]))
        return decoded.tolist()
    return list(raw)


def layout(result):
    return (result.get("plotly_figure") or {}).get("layout", {})


def title_text(result):
    raw = layout(result).get("title")
    if isinstance(raw, dict):
        return raw.get("text")
    return raw
