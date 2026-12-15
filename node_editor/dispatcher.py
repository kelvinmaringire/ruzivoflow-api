from node_editor.utils.data.read_csv import read_csv
from node_editor.utils.data.read_json import read_json
from node_editor.utils.data.read_excel import read_excel
from node_editor.utils.data.save_file import save_file
from node_editor.utils.miscellaneous.python_code.node import python_code
from node_editor.utils.miscellaneous.fuzzy_join import fuzzy_join
from node_editor.utils.miscellaneous.rest_api import rest_api
from node_editor.utils.miscellaneous.write_sql import write_sql
from node_editor.utils.miscellaneous.report import report
from node_editor.utils.miscellaneous.send_mail import send_mail
from node_editor.save_code import save_code
from node_editor.scheduler import scheduler_noop
from node_editor.utils.miscellaneous.condition_router import condition_router
from node_editor.utils.data.get_api import get_api
from node_editor.utils.data.read_sql import read_sql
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
from node_editor.utils.machine_learning.feature_rank import feature_rank
from node_editor.utils.machine_learning.clustering import clustering
from node_editor.utils.text_ai.text_loader import text_loader
from node_editor.utils.text_ai.text_cleaner import text_cleaner
from node_editor.utils.text_ai.tokenizer import tokenizer
from node_editor.utils.text_ai.text_embedding import text_embedding
from node_editor.utils.text_ai.text_classification import text_classification
from node_editor.utils.text_ai.sentiment_analysis import sentiment_analysis
from node_editor.utils.text_ai.similarity_search import similarity_search
from node_editor.utils.text_ai.ner import ner
from node_editor.utils.text_ai.save_document import save_document


def ai_assistant_noop(form_data: dict) -> dict:
    """Existing workflows may still hold a hidden ai_assistant NodeItem; never run it."""
    return {
        "status": "skipped",
        "message": "AI Assistant nodes are not run in the graph.",
        "form_data": form_data or {},
    }

READER_FUNCTIONS = {
    "read_csv": read_csv,
    "read_json": read_json,
    "read_excel": read_excel,
    "save_file": save_file,
    "python_code": python_code,
    "get_api": get_api,
    "api": get_api,
    "read_sql": read_sql,
    "write_sql": write_sql,
    "report": report,
    "send_mail": send_mail,
    "SendMail": send_mail,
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
    "save_code": save_code,
    "saveCode": save_code,
    "scheduler": scheduler_noop,
    "Scheduler": scheduler_noop,
    "ai_assistant": ai_assistant_noop,
    "aiAssistant": ai_assistant_noop,
    "condition_router": condition_router,
    "conditional": condition_router,
    "if_else": condition_router,
    "branch": condition_router,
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
    "feature_rank": feature_rank,
    "feature_importance": feature_rank,
    "clustering": clustering,
    "cluster": clustering,
    "text_loader": text_loader,
    "textLoader": text_loader,
    "load_text": text_loader,
    "text_cleaner": text_cleaner,
    "textCleaner": text_cleaner,
    "clean_text": text_cleaner,
    "tokenizer": tokenizer,
    "tokenize": tokenizer,
    "Tokenizer": tokenizer,
    "text_embedding": text_embedding,
    "textEmbedding": text_embedding,
    "embed_text": text_embedding,
    "text_classification": text_classification,
    "textClassification": text_classification,
    "classify_text": text_classification,
    "sentiment_analysis": sentiment_analysis,
    "sentimentAnalysis": sentiment_analysis,
    "sentiment": sentiment_analysis,
    "similarity_search": similarity_search,
    "similaritySearch": similarity_search,
    "search_similar": similarity_search,
    "ner": ner,
    "named_entity_recognition": ner,
    "extract_entities": ner,
    "save_document": save_document,
    "saveDocument": save_document,
    "write_document": save_document,
}


def get_reader_function(original_id):
    return READER_FUNCTIONS.get(original_id)
