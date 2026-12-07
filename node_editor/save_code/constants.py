"""
Save Code package constants.
"""
from __future__ import annotations

CODE_PY_SUFFIX = "_code_py"
CODE_NB_SUFFIX = "_code_notebook"
CODE_REQ_SUFFIX = "_code_requirements"

SKIP_TYPES = frozenset({
    "save_code", "saveCode", "scheduler", "Scheduler",
    # Hidden system NodeItem for the chat AI Assistant feature (see
    # views.py's workflow ai_assistant endpoints) — every workflow has one
    # regardless of what the user actually placed on the canvas, so it must
    # never count toward the graph's Nodes/Execution steps or appear in
    # generated code; it isn't a data node at all.
    "ai_assistant", "aiAssistant",
})

# Nodes that render a figure instead of transforming data. Their emitted
# lines pass the frame straight through and end in `{stem}_fig.show()`.
# Split by the plotly module each one needs (generate.py gates the import on
# it); PX_CHART_TYPES | GO_CHART_TYPES is the full set, which emitters.py
# dispatches on and generate.py uses to decide a chart-final export ends on
# the chart rather than a redundant `.head()` of the unchanged input.
PX_CHART_TYPES = frozenset({
    "bar_chart", "line_chart", "scatter_plot", "pie_chart", "time_series", "box_plot",
})
GO_CHART_TYPES = frozenset({"heatmap", "treemap"})
CHART_TYPES = PX_CHART_TYPES | GO_CHART_TYPES

TYPE_ALIASES = {
    "api": "get_api",
    "join": "merge",
    "join_merge": "merge",
    "REST_API": "rest_api",
    "saveCode": "save_code",
    "SendMail": "send_mail",
    "conditional": "condition_router",
    "if_else": "condition_router",
    "branch": "condition_router",
    "feature_selection": "feature_select",
    "Preprocess": "preprocess",
    "preprocessing": "preprocess",
    "evaluate": "evaluation",
    "feature_importance": "feature_rank",
    "cluster": "clustering",
    "textLoader": "text_loader",
    "load_text": "text_loader",
    "textCleaner": "text_cleaner",
    "clean_text": "text_cleaner",
    "tokenize": "tokenizer",
    "Tokenizer": "tokenizer",
    "textEmbedding": "text_embedding",
    "embed_text": "text_embedding",
    "textClassification": "text_classification",
    "classify_text": "text_classification",
    "sentimentAnalysis": "sentiment_analysis",
    "sentiment": "sentiment_analysis",
    "similaritySearch": "similarity_search",
    "search_similar": "similarity_search",
    "named_entity_recognition": "ner",
    "extract_entities": "ner",
    "saveDocument": "save_document",
    "write_document": "save_document",
}

SECRET_KEYS = frozenset({
    "token", "password", "secret", "api_key", "apiKey", "authorization",
    "access_token", "accessToken", "client_secret", "clientSecret",
})


def normalize_type(raw: str) -> str:
    raw = str(raw or "")
    return TYPE_ALIASES.get(raw, raw)
