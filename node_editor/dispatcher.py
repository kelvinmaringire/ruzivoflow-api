from node_editor.utils.data.read_csv import read_csv
from node_editor.utils.data.read_json import read_json
from node_editor.utils.data.read_excel import read_excel
from node_editor.utils.data.save_file import save_file
from node_editor.utils.miscellaneous.python_code import python_code
from node_editor.utils.miscellaneous.fuzzy_join import fuzzy_join
from node_editor.utils.miscellaneous.rest_api import rest_api
from node_editor.utils.miscellaneous.scraper import scraper
from node_editor.utils.data.api import get_api
from node_editor.utils.data.filter import filter_dataframe
from node_editor.utils.data.cleaning import cleaning
from node_editor.utils.data.aggregation import aggregation
from node_editor.utils.visualization.bar_chart import bar_chart
from node_editor.utils.visualization.line_chart import line_chart
from node_editor.utils.visualization.scatter_plot import scatter_plot
from node_editor.utils.visualization.pie_chart import pie_chart
from node_editor.utils.visualization.heatmap import heatmap
from node_editor.utils.visualization.time_series import time_series
from node_editor.utils.visualization.box_plot import box_plot
from node_editor.utils.visualization.treemap import treemap
from node_editor.utils.data.flatten import flatten
from node_editor.utils.data.inspect import inspect
from node_editor.utils.data.schema_editor import schema_editor
from node_editor.utils.data.merge import merge

READER_FUNCTIONS = {
    "read_csv": read_csv,
    "read_json": read_json,
    "read_excel": read_excel,
    "save_file": save_file,
    "python_code": python_code,
    "get_api": get_api,
    "api": get_api,
    "filter": filter_dataframe,
    "cleaning": cleaning,
    "aggregation": aggregation,
    "bar_chart": bar_chart,
    "line_chart": line_chart,
    "scatter_plot": scatter_plot,
    "pie_chart": pie_chart,
    "heatmap": heatmap,
    "time_series": time_series,
    "box_plot": box_plot,
    "treemap": treemap,
    "flatten": flatten,
    "inspect": inspect,
    "schema_editor": schema_editor,
    "merge": merge,
    "join": merge,
    "join_merge": merge,
    "fuzzy_join": fuzzy_join,
    "rest_api": rest_api,
    "REST_API": rest_api,
    "scraper": scraper,
    "SCRAPER": scraper,
}


def get_reader_function(original_id):
    return READER_FUNCTIONS.get(original_id)
