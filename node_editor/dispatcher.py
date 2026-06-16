from node_editor.utils.data.read_csv import read_csv
from node_editor.utils.data.read_json import read_json
from node_editor.utils.data.read_excel import read_excel
from node_editor.utils.data.save_file import save_file
from node_editor.utils.miscellaneous.python_code import python_code
from node_editor.utils.miscellaneous.fuzzy_join import fuzzy_join
from node_editor.utils.miscellaneous.rest_api import rest_api
from node_editor.utils.miscellaneous.scraper import scraper
from node_editor.utils.miscellaneous.save_pipeline import save_pipeline
from node_editor.utils.miscellaneous.load_pipeline import load_pipeline
from node_editor.utils.miscellaneous.scheduler import schedule_pipeline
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
from node_editor.utils.machine_learning.feature_select import feature_select
from node_editor.utils.machine_learning.split_data import split_data
from node_editor.utils.machine_learning.preprocess import preprocess
from node_editor.utils.machine_learning.train import train
from node_editor.utils.machine_learning.evaluation import evaluation
from node_editor.utils.machine_learning.predict import predict
from node_editor.utils.machine_learning.save_model import save_model
from node_editor.utils.machine_learning.load_model import load_model
from node_editor.utils.machine_learning.cross_validation import cross_validation
from node_editor.utils.machine_learning.hyper_tuning import hyper_tuning
from node_editor.utils.machine_learning.feature_rank import feature_rank
from node_editor.utils.machine_learning.threshold_tuner import threshold_tuner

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
    "save_pipeline": save_pipeline,
    "savePipeline": save_pipeline,
    "load_pipeline": load_pipeline,
    "loadPipeline": load_pipeline,
    "schedule_pipeline": schedule_pipeline,
    "schedulePipeline": schedule_pipeline,
    "scheduler": schedule_pipeline,
    "feature_select": feature_select,
    "feature_selection": feature_select,
    "split_data": split_data,
    "preprocess": preprocess,
    "Preprocess": preprocess,
    "preprocessing": preprocess,
    "train": train,
    "evaluation": evaluation,
    "evaluate": evaluation,
    "predict": predict,
    "save_model": save_model,
    "load_model": load_model,
    "cross_validation": cross_validation,
    "cross_validate": cross_validation,
    "hyper_tuning": hyper_tuning,
    "hyperparameter_tuning": hyper_tuning,
    "feature_rank": feature_rank,
    "feature_importance": feature_rank,
    "threshold_tuner": threshold_tuner,
}


def get_reader_function(original_id):
    return READER_FUNCTIONS.get(original_id)
