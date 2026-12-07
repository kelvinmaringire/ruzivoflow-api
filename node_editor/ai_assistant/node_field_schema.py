"""
Lightweight required-form_data-field registry per node type, keyed by the
canonical Node.html_id (the same identifiers listed in the AI catalog and
dispatcher.READER_FUNCTIONS).

This is a quality gate, not a re-implementation of each handler's full validation:
- "required": keys that must be present and truthy, full stop.
- "required_one_of": groups of alternative keys (legacy vs. new field names, or
  mutually exclusive modes like aggregation's pivot vs. groupby); at least one
  key in each group must be present and truthy.

Deliberately NOT modeled here: anything that resolves from upstream graph
connections rather than form_data (merge's two input sources, predict's
model/data sources, train/preprocess inheriting target_column from an ancestor
Feature Select), and formData shapes where a genuinely correct answer needs
the real dataframe (e.g. merge's conflict_resolution="manual" needing
manual_renames to cover every overlapping column — unknowable from formData
alone). Those nodes/cases are intentionally left unmodeled rather than
guessed at — a false "incomplete" flag on a node that actually works is worse
than an occasional miss.

NODE_CUSTOM_VALIDATORS covers gaps that *did* need modeling because a plain
required/required_one_of key check would wave through formData that's
present-and-truthy but still useless at run time — either because every entry
inside a list/dict is garbage (e.g. `aggregation_rules: [{}]`, or `join_keys:
{"left": [], "right": []}`), because a step is "enabled" but empty (cleaning,
schema_editor — see each step's real content requirements in
schema_editor.py's `_compile_ui_step`), or because a whole second, independent
condition has to hold too (aggregation needs group_by/pivot_rows/time_bucket
alongside aggregation_rules; filter's gte/lte need a real value, not just an
operator). Nodes with this shape (aggregation, filter, merge, fuzzy_join,
cleaning, schema_editor) get a validator here instead; it takes precedence
over their NODE_FIELD_SCHEMA entry, which is kept only so build_node_catalog
can still show the Planner a required_fields/required_field_shapes hint.

Source: manual audit of each handler in node_editor/utils/**/*.py, cross-checked
against each node's canonical `arguments.required` in node_schemas.py.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from node_editor.utils.data.aggregation import _is_pivot_mode as _agg_is_pivot_mode

NODE_FIELD_SCHEMA: Dict[str, Dict[str, List]] = {
    "read_csv": {"required": ["file_id"]},
    "read_excel": {"required": ["file_id"]},
    "read_json": {"required": ["file_id"]},
    # split_mode has a default, so it is not required for the node to run — it
    # is listed so the Planner is handed its enum in required_field_shapes and
    # picks a mode deliberately. Asked for "summarise this PDF", the default
    # (one row holding the whole document) is right; asked to "find the pages
    # that mention X", it needs to know `page` exists.
    "text_loader": {"required": ["file_id", "split_mode"]},
    # Every operation defaults to off, so a Text Cleaner with no operations set
    # is a node that copies its input through unchanged — syntactically fine,
    # silently pointless. _text_cleaner_missing below is what enforces it;
    # this entry exists so build_node_catalog hands the Planner the operations
    # map's shape and the full list of names it may switch on.
    "text_cleaner": {"required": ["operations"]},
    # mode has a default, so a Tokenizer runs without it — it is listed so the
    # Planner is handed the enum and picks word/sentence/subword/character
    # deliberately rather than falling into "word" when the user asked to split
    # a document into sentences.
    "tokenizer": {"required": ["mode"]},
    # execute_embedding is the same opt-in guard as report's execute_report,
    # and for the same reason: without it the node saves its config and
    # produces no vectors, so every node downstream then fails. provider is
    # listed because the choice is consequential — tfidf is lexical while
    # spacy is semantic, and a workflow asked for semantic search would run
    # perfectly on tfidf and answer the wrong question.
    "text_embedding": {"required": ["provider", "execute_embedding"]},
    # labels carries the whole configuration — the names AND the keywords or
    # examples that drive them. _text_classification_missing below enforces
    # what a usable one looks like; this entry hands the Planner the shape.
    "text_classification": {"required": ["method", "labels"]},
    # Everything has a default, so a Sentiment Analysis node runs with no
    # configuration at all. scale is listed so the Planner picks three- or
    # five-point deliberately rather than defaulting when the user asked to
    # separate "very negative" reviews from merely negative ones.
    "sentiment_analysis": {"required": ["scale"]},
    # query is the one field with no sensible default: a Similarity Search
    # without it has nothing to search for, and every other setting is a
    # refinement of an answer it cannot produce.
    "similarity_search": {"required": ["query"]},
    # Everything has a default, so an NER node runs with no configuration at
    # all. output_mode is listed because the three shapes feed different next
    # nodes: a Planner asked to count mentions per organisation needs the
    # one-row-per-entity table, and defaulting into it by accident is not the
    # same as choosing it.
    "ner": {"required": ["output_mode"]},
    # The one field with no safe default: writing a .txt when the workflow
    # wanted a .pdf produces a file nobody asked for and no error to notice
    # it by.
    "save_document": {"required": ["format"]},
    # execute_request=True is how an AI-created node actually fetches data —
    # unlike a human-configured node, it can never have a browser-fetched
    # `response` already sitting in formData, so without execute_request the
    # handler raises "No API response data found. Run the API request first."
    # on the very next (e.g. scheduled) run.
    "get_api": {"required": ["url", "execute_request"]},
    "read_sql": {
        "required": ["db_type", "host", "database", "username"],
        "required_one_of": [["query", "table"]],
    },
    # execute_write is to write_sql what execute_request is to get_api: the
    # node deliberately refuses to touch the database without it (every panel
    # save runs the handler, and an append firing on each save would duplicate
    # rows), so an AI-created node that omits it silently writes nothing.
    "write_sql": {
        "required": ["db_type", "host", "database", "username", "table", "execute_write"],
    },
    # Same opt-in guard as write_sql/get_api: without execute_report the node
    # saves its config and produces no document. format is listed so the
    # Planner picks pdf/docx deliberately rather than leaving it to the default
    # when the user asked for a Word file.
    "report": {"required": ["format", "execute_report"]},
    # execute_send is the same opt-in guard again, and the one with the least
    # forgiving failure mode: without it the node saves its config and mails
    # nothing, and with it wrongly set an ordinary config save would deliver a
    # real email that cannot be recalled. to/subject are listed because an
    # AI-created node missing either fails at run time rather than sending
    # something blank.
    "send_mail": {"required": ["to", "subject", "execute_send"]},

    "flatten": {"required": ["nested_columns"]},
    "filter": {"required_one_of": [["filter_pipeline", "filter_column"]]},
    # The real rule — (pivot_mode AND pivot_rows AND pivot_values) OR
    # (aggregation_rules AND (group_by OR time_bucket)) — isn't expressible by
    # this flat required/required_one_of shape; _aggregation_missing below is
    # what actually enforces it. The extra names here only feed
    # build_node_catalog's Planner hint (and its required_field_shapes
    # lookup). pivot_mode and pivot_values earn their place the same way
    # group_by did: leaving them out is how the Planner came back with
    # pivot_rows alone, on a node whose pivot_mode default is False — so the
    # group-by branch ran and failed with "Add at least one aggregation rule".
    "aggregation": {
        "required_one_of": [["aggregation_rules", "pivot_rows"]],
        "required": ["group_by", "pivot_mode", "pivot_values"],
    },

    "merge": {"required_one_of": [["join_keys", "key_mappings", "left_on"]]},
    "fuzzy_join": {"required_one_of": [["match_keys", "match_columns_left"]]},

    "save_file": {"required": ["format"]},

    "bar_chart": {"required": ["x_column", "y_column"]},
    "line_chart": {"required": ["x_column", "y_column"]},
    "scatter_plot": {"required": ["x_column", "y_column"]},
    "pie_chart": {"required": ["labels_column", "values_column"]},
    "heatmap": {
        "required": ["x_column", "y_column"],
        "required_one_of": [["z_column", "values_column", "value_column"]],
    },
    # x_column is the canonical/AI-facing field name (node_schemas.py); the
    # handler also accepts the legacy alias date_column via _pick, but the
    # hint has to say x_column or the Planner is never told to set the field
    # it's actually shown in required_field_shapes.
    "time_series": {
        "required": ["x_column"],
        "required_one_of": [["y_columns", "y_column"]],
    },
    "box_plot": {"required_one_of": [["y_columns", "y_column", "values_column", "values_columns"]]},
    "treemap": {"required": ["labels_column", "parents_column"]},

    "feature_select": {"required": ["target_column"]},
    "train": {"required": ["target_column", "task_type"]},

    "python_code": {"required": ["code"]},
    # execute_request=True — same reasoning as get_api: an AI-created node has
    # no pre-existing browser-fetched response, so without it rest_api() just
    # no-ops (no exception, but produces nothing and every downstream node
    # then fails with "No input data. Run the parent node first.").
    "rest_api": {"required": ["url", "execute_request"]},
    "condition_router": {
        "required": ["column"],
        "required_one_of": [["threshold", "value"], ["true_branch", "false_branch"]],
    },

    "cleaning": {"required": ["cleaning_pipeline"]},
    "schema_editor": {"required": ["schema_pipeline"]},
}


def _has_rule_with_column(rules: Any) -> bool:
    return isinstance(rules, list) and any(
        isinstance(r, dict) and r.get("column") for r in rules
    )


def _has_group_by(form_data: Dict[str, Any]) -> bool:
    group_by = form_data.get("group_by")
    if isinstance(group_by, str):
        return bool(group_by.strip())
    return bool(group_by)


def _has_time_bucket(form_data: Dict[str, Any]) -> bool:
    return bool(form_data.get("time_bucket_column")) and bool(form_data.get("time_bucket"))


def _has_columns(value: Any) -> bool:
    """True when a pivot_rows/pivot_values-shaped field names a real column."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(c is not None and str(c).strip() for c in value)
    return False


def _aggregation_missing(form_data: Dict[str, Any]) -> List[str]:
    # aggregate_dataframe picks its branch with _is_pivot_mode() — imported
    # here rather than re-implemented, so "which branch will actually run"
    # can't drift from what the handler does. Each branch is then checked
    # against what that branch alone needs.
    if _agg_is_pivot_mode(form_data):
        missing: List[str] = []
        if not _has_columns(form_data.get("pivot_rows")):
            missing.append("pivot_rows (pivot mode needs at least one row key)")
        if not _has_columns(form_data.get("pivot_values")):
            missing.append("pivot_values (pivot mode needs at least one value column)")
        return missing

    # Group-by branch. Pivot fields filled in while pivot_mode is still off
    # used to pass: a truthy pivot_rows was accepted as proof of a pivot
    # config without ever checking the switch. The node was reported complete,
    # then died at run time on "Add at least one aggregation rule (column +
    # operation)" — because group-by is the branch that actually ran, and it
    # ignores pivot_rows entirely.
    if _has_columns(form_data.get("pivot_rows")) or _has_columns(form_data.get("pivot_values")):
        return [
            "pivot_mode: true — pivot_rows/pivot_values are set but pivot mode is "
            "off, so the group-by branch runs instead and ignores them",
        ]
    if not _has_rule_with_column(form_data.get("aggregation_rules")):
        return ["aggregation_rules or pivot_rows (need at least one real rule: column + operation)"]
    # Reported live: aggregation_rules alone isn't enough outside pivot mode —
    # the handler also needs group_by (or time_bucket_column + time_bucket) to
    # know what to group by, and raises "Provide at least one group_by column,
    # or use pivot mode / time bucketing" at run time if it's missing.
    if _has_group_by(form_data) or _has_time_bucket(form_data):
        return []
    return [
        "group_by (or pivot_rows, or time_bucket_column + time_bucket) — "
        "group-by mode needs at least one grouping column",
    ]


# Aliases that normalize to filter.py's greater_than_or_equal/less_than_or_equal
# — the only two ops the handler requires a non-empty value for (raises
# 'Filter operator "..." requires a value for column "..."' otherwise). The
# canonical/AI-facing enum (node_schemas.py) only ever produces gte/lte.
_FILTER_OPS_REQUIRING_VALUE = frozenset({"gte", "lte", "gt", "lt", ">=", "<=", ">", "<"})


def _filter_condition_is_usable(condition: Any) -> bool:
    if not (isinstance(condition, dict) and condition.get("column") and condition.get("operator")):
        return False
    operator = str(condition.get("operator")).strip().lower()
    if operator not in _FILTER_OPS_REQUIRING_VALUE:
        return True
    value = condition.get("value")
    return value is not None and str(value).strip() != ""


def _filter_missing(form_data: Dict[str, Any]) -> List[str]:
    if form_data.get("filter_column"):
        return []
    pipeline = form_data.get("filter_pipeline")
    if isinstance(pipeline, list) and any(_filter_condition_is_usable(c) for c in pipeline):
        return []
    return [
        "filter_pipeline or filter_column (need at least one real condition: column + operator, "
        "plus a value for gte/lte comparisons)",
    ]


def _join_keys_missing(form_data: Dict[str, Any], keys_field: str, legacy_left_field: str) -> List[str]:
    join_keys = form_data.get(keys_field)
    if isinstance(join_keys, dict) and join_keys.get("left") and join_keys.get("right"):
        return []
    if form_data.get("key_mappings"):
        return []
    if form_data.get(legacy_left_field):
        return []
    return [f"{keys_field} (need non-empty left and right key lists)"]


def _merge_missing(form_data: Dict[str, Any]) -> List[str]:
    return _join_keys_missing(form_data, "join_keys", "left_on")


def _fuzzy_join_missing(form_data: Dict[str, Any]) -> List[str]:
    return _join_keys_missing(form_data, "match_keys", "match_columns_left")


def _cleaning_step_is_usable(step: Any) -> bool:
    if not (isinstance(step, dict) and step.get("enabled")):
        return False
    # duplicates is the one cleaning step that raises rather than no-oping:
    # mode="subset" with an empty subset_columns hits cleaning.py's
    # "Duplicate removal by column requires at least one column in
    # subset_columns" at run time. Every other step either has a safe default
    # (mode="all") or degrades to a no-op instead of raising, so they don't
    # need the same scrutiny here.
    if step.get("step") != "duplicates":
        return True
    config = step.get("config") or {}
    mode = str(config.get("mode", "all")).strip().lower()
    return mode != "subset" or bool(config.get("subset_columns"))


def _cleaning_missing(form_data: Dict[str, Any]) -> List[str]:
    pipeline = form_data.get("cleaning_pipeline")
    if isinstance(pipeline, list) and any(_cleaning_step_is_usable(s) for s in pipeline):
        return []
    # Every step ships with a default config (see cleaning's schema in
    # node_schemas.py), but every step also defaults to enabled=False — a
    # pipeline left as-is is a syntactically valid, fully-populated no-op
    # that silently passes the data straight through.
    return [
        "cleaning_pipeline (need at least one step with enabled: true and, for a "
        "subset-mode duplicates step, a non-empty subset_columns)",
    ]


# One "has real content" check per schema_editor step type, mirroring exactly
# what schema_editor.py's _compile_ui_step() itself requires before it stops
# returning None (a silent no-op) for that step — same field names, same
# from/to-style entry checks.
_SCHEMA_STEP_HAS_CONTENT: Dict[str, Callable[[Dict[str, Any]], bool]] = {
    "rename": lambda cfg: any(
        isinstance(r, dict) and r.get("from") and r.get("to") for r in cfg.get("renames") or []
    ),
    "drop": lambda cfg: bool(cfg.get("columns")),
    "duplicate": lambda cfg: any(
        isinstance(d, dict) and d.get("column") and d.get("new_name") for d in cfg.get("duplicates") or []
    ),
    "dtypes": lambda cfg: any(
        isinstance(o, dict) and o.get("column") and o.get("target_type") for o in cfg.get("overrides") or []
    ),
    "reorder": lambda cfg: bool(cfg.get("column_order")),
    "sort": lambda cfg: any(
        isinstance(sk, dict) and sk.get("column") for sk in cfg.get("sort_keys") or []
    ),
    "rank": lambda cfg: any(
        isinstance(r, dict) and r.get("column") for r in cfg.get("ranks") or []
    ),
    "calculate": lambda cfg: any(
        isinstance(e, dict) and str(e.get("output_column") or "").strip()
        and str(e.get("expression") or "").strip()
        for e in cfg.get("expressions") or []
    ),
}


def _schema_editor_step_is_usable(step: Any) -> bool:
    if not (isinstance(step, dict) and step.get("enabled")):
        return False
    content_check = _SCHEMA_STEP_HAS_CONTENT.get(step.get("step"))
    if content_check is None:
        return False
    config = step.get("config") or {}
    return isinstance(config, dict) and content_check(config)


def _schema_editor_missing(form_data: Dict[str, Any]) -> List[str]:
    pipeline = form_data.get("schema_pipeline")
    if isinstance(pipeline, list) and any(_schema_editor_step_is_usable(s) for s in pipeline):
        return []
    # Same shape as cleaning: an enabled step with an empty config (e.g.
    # rename with renames: []) compiles to None and is silently dropped by
    # schema_editor.py rather than raising — a pipeline can be "fully
    # enabled" and still be a no-op.
    return [
        "schema_pipeline (need at least one enabled step with real content, e.g. "
        "rename needs renames, drop needs columns)",
    ]


def _text_cleaner_missing(form_data: Dict[str, Any]) -> List[str]:
    """A Text Cleaner needs at least one operation actually switched on.

    Same shape of trap as cleaning_pipeline: the operations map arrives fully
    populated with every key present and every value false, which is truthy at
    the top level and passes a plain key check while doing nothing at all.
    Unknown names are the other half — the node raises on those at run time,
    so flagging them here turns a failed run into a fixable report.
    """
    from node_editor.utils.text_ai.text_cleaner import (
        EXECUTION_ORDER,
        TextCleanerError,
        resolve_operations,
    )

    try:
        enabled = resolve_operations(form_data)
    except TextCleanerError as exc:
        return [str(exc)]
    if enabled:
        return []
    return [
        "operations (switch at least one on, e.g. "
        f"{{\"lowercase\": true}}; available: {', '.join(EXECUTION_ORDER)})",
    ]


def _tokenizer_missing(form_data: Dict[str, Any]) -> List[str]:
    """A named mode has to be one the node actually has.

    resolve_mode raises on anything else at run time, so catching it here turns
    a failed workflow into a report the Planner can act on. An absent mode is
    fine — default_form_data supplies "word".
    """
    from node_editor.utils.text_ai.tokenizer import TokenizerError, resolve_mode

    try:
        resolve_mode(form_data)
    except TokenizerError as exc:
        return [str(exc)]
    return []


def _text_embedding_missing(form_data: Dict[str, Any]) -> List[str]:
    """A named provider/model/pooling has to be one the node has, and it has to
    be told to actually embed.

    The model name is only shape-checked here, not loaded: whether
    en_core_web_md is installed is a property of the server, and a plan should
    not be rejected at build time for something an administrator fixes.
    """
    from node_editor.utils.text_ai.text_embedding import (
        TextEmbeddingError,
        resolve_pooling,
        resolve_provider,
        resolve_spacy_model,
    )

    missing: List[str] = []
    try:
        provider = resolve_provider(form_data)
        if provider == "spacy":
            if form_data.get("spacy_model"):
                resolve_spacy_model(form_data)
            if form_data.get("pooling"):
                resolve_pooling(form_data)
    except TextEmbeddingError as exc:
        return [str(exc)]

    if not form_data.get("execute_embedding"):
        missing.append(
            "execute_embedding: true (without it the node saves its settings and "
            "produces no vectors)"
        )
    return missing


def _text_classification_missing(form_data: Dict[str, Any]) -> List[str]:
    """Labels present but unusable is the failure mode here.

    A labels list arrives looking complete — names filled in, structure valid —
    while every label has an empty keywords array, which classifies the whole
    table as "unclassified". resolve_labels already draws every one of those
    lines, so it is reused rather than re-implemented.
    """
    from node_editor.utils.text_ai.text_classification import (
        TextClassificationError,
        resolve_classification_type,
        resolve_labels,
        resolve_method,
    )

    try:
        method = resolve_method(form_data)
        classification_type = resolve_classification_type(form_data)
        resolve_labels(form_data, method, classification_type)
    except TextClassificationError as exc:
        return [str(exc)]
    return []


def _sentiment_analysis_missing(form_data: Dict[str, Any]) -> List[str]:
    """A named scale, model or lexicon has to be one the node can use."""
    from node_editor.utils.text_ai.sentiment_analysis import (
        SentimentAnalysisError,
        resolve_lexicon,
        resolve_scale,
        resolve_spacy_model,
    )

    try:
        resolve_scale(form_data)
        resolve_spacy_model(form_data)
        resolve_lexicon(form_data)
    except SentimentAnalysisError as exc:
        return [str(exc)]
    return []


def _similarity_search_missing(form_data: Dict[str, Any]) -> List[str]:
    """A query is required, and a named metric has to be one the node has."""
    from node_editor.utils.text_ai.similarity_search import (
        SimilaritySearchError,
        resolve_metric,
        resolve_query,
    )

    try:
        resolve_query(form_data)
        resolve_metric(form_data)
    except SimilaritySearchError as exc:
        return [str(exc)]
    return []


def _ner_missing(form_data: Dict[str, Any]) -> List[str]:
    """The output shape, the entity types and any custom phrases all have to be
    things the node has. A type name it does not know is the likeliest mistake
    an AI-written config makes here — spaCy's own labels are the obvious guess,
    and this node reports LOCATION where spaCy says GPE."""
    from node_editor.utils.text_ai.ner import (
        NERError,
        resolve_entity_types,
        resolve_extra_entities,
        resolve_output_mode,
        resolve_spacy_model,
    )

    # A custom validator replaces the NODE_FIELD_SCHEMA check rather than
    # running alongside it, so the one required field has to be asked for here
    # too — resolve_output_mode would happily default an absent one.
    if not form_data.get("output_mode"):
        return ["output_mode"]

    try:
        resolve_output_mode(form_data)
        resolve_entity_types(form_data)
        resolve_extra_entities(form_data)
        resolve_spacy_model(form_data)
    except NERError as exc:
        return [str(exc)]
    return []


def _save_document_missing(form_data: Dict[str, Any]) -> List[str]:
    """A format is required, and a named one has to be one the node writes."""
    from node_editor.utils.text_ai.save_document import (
        SaveDocumentError,
        resolve_format,
    )

    # A custom validator replaces the NODE_FIELD_SCHEMA check rather than
    # running alongside it, so the required field is asked for here too.
    if not form_data.get("format"):
        return ["format"]

    try:
        resolve_format(form_data)
    except SaveDocumentError as exc:
        return [str(exc)]
    return []


NODE_CUSTOM_VALIDATORS: Dict[str, Callable[[Dict[str, Any]], List[str]]] = {
    "save_document": _save_document_missing,
    "text_cleaner": _text_cleaner_missing,
    "ner": _ner_missing,
    "similarity_search": _similarity_search_missing,
    "sentiment_analysis": _sentiment_analysis_missing,
    "text_classification": _text_classification_missing,
    "tokenizer": _tokenizer_missing,
    "text_embedding": _text_embedding_missing,
    "aggregation": _aggregation_missing,
    "filter": _filter_missing,
    "merge": _merge_missing,
    "fuzzy_join": _fuzzy_join_missing,
    "cleaning": _cleaning_missing,
    "schema_editor": _schema_editor_missing,
}


def missing_required_fields(node_html_id: str, form_data: Dict[str, Any]) -> List[str]:
    """Return a list of human-readable missing-field descriptions, empty if OK."""
    validator = NODE_CUSTOM_VALIDATORS.get(node_html_id)
    if validator:
        return validator(form_data)

    schema = NODE_FIELD_SCHEMA.get(node_html_id)
    if not schema:
        return []

    missing: List[str] = []
    for key in schema.get("required", []):
        if not form_data.get(key):
            missing.append(key)
    for group in schema.get("required_one_of", []):
        if not any(form_data.get(key) for key in group):
            missing.append(" or ".join(group))
    return missing
