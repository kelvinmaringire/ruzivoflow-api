"""
Embed verbatim, framework-free slices of the real node implementations into
exported scripts.

Several nodes (filter, cleaning, aggregation, schema_editor, merge, fuzzy_join,
condition_router, split_data) carry non-trivial transform logic — dtype-aware
comparisons, multi-step pipelines, safe expression evaluation, join-conflict
resolution, fuzzy-match scoring. Hand-duplicating that logic as one-off pandas
expressions in emitters.py is exactly how past exports drifted from real
behavior (see read_sql/get_api/flatten fixes). Instead, we lift the exact
source of each module's pure functions (no Document/NodeItem/Wagtail I/O) via
`ast.get_source_segment` and paste them verbatim into the generated script, so
the export is byte-for-byte the same logic as the live node, forever in sync.

Only add names here that are genuinely pure (operate only on the dataframe /
plain dicts / stdlib+numpy+pandas). Anything touching NodeItem, Document, or
Django settings must stay out — those are re-expressed by the emitter using
plain variables (df, form_data-shaped literals) instead.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import io
import tokenize
from typing import Dict, FrozenSet, List, Mapping, Optional, Set, Tuple

# Names a node's OWN emitted lines call (see emitters.py) — the export's
# entry points into an embedded block. Unlike the block-internal helpers
# below they can never be renamed away, because the call sites live in
# emitters.py's f-strings, not in any block we rewrite here.
_ENTRY_POINTS = frozenset({
    "apply_filter_pipeline", "_compare_values_for_equals", "_mask_numeric_compare",
    "run_aggregation", "_run_pivot", "_validate_time_bucket_column",
    "merge_pair", "run_fuzzy_join", "evaluate_condition", "resolve_column_value",
    "run_split_data", "_run_pipeline", "execute_schema_editor",
    "_apply_cast", "_apply_calculate",
    "run_clustering", "run_feature_schema",
    "run_fit_preprocess", "run_train", "run_feature_rank", "run_evaluation",
    "run_predict", "run_rest_api", "load_text_document", "apply_text_cleaner",
    "apply_tokenizer", "apply_text_embedding", "apply_text_classification",
    "apply_sentiment_analysis", "apply_similarity_search", "apply_ner",
    "build_document",
})

# node type -> ordered (module_path, name) pairs to embed, in dependency order.
_SOURCE_ITEMS: Dict[str, List[Tuple[str, str]]] = {
    "merge": [
        ("node_editor.utils.data.merge", "_JOIN_TYPES"),
        ("node_editor.utils.data.merge", "_CONFLICT_MODES"),
        ("node_editor.utils.data.merge", "_pick"),
        ("node_editor.utils.data.merge", "_parse_join_key_mapping"),
        ("node_editor.utils.data.merge", "_non_key_overlap"),
        ("node_editor.utils.data.merge", "_normalize_manual_renames"),
        ("node_editor.utils.data.merge", "_resolve_conflict_resolution"),
        ("node_editor.utils.data.merge", "_validate_manual_renames"),
        ("node_editor.utils.data.merge", "_validate_keys_in_frames"),
        ("node_editor.utils.data.merge", "_apply_output_column_selection"),
        ("node_editor.utils.data.merge", "merge_pair"),
    ],
    "fuzzy_join": [
        ("node_editor.utils.miscellaneous.fuzzy_join", "_pick"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "build_key"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_ascii_fold"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_PREPROCESSING_PROFILES"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_DEFAULT_STOPWORDS"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_PUNCT_RE"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_resolve_preprocessing_config"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "preprocess_string"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_normalize_match_keys"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_SCORER_MAP"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_ALLOWED_SCORERS"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_get_scorer"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_BLOCKING_STRATEGIES"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_blocking_bucket_key"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_build_blocking_index"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_apply_conflict_resolution"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_validate_columns"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_clamp_threshold"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_row_without_internal"),
        ("node_editor.utils.miscellaneous.fuzzy_join", "_enrich_row"),
    ],
    # rest_api.py's request path. The node's whole point is POSTing the upstream
    # table as the request body — the old export emitted url/headers/params and
    # no body at all, so it sent nothing and never touched the upstream frame.
    #
    # Not embedded: _upstream_dataframe / _upstream_json_records /
    # _upstream_json_body (they load the parent's parquet through Django; the
    # export already has the frame as a variable), the auth-obtain request
    # (_execute_auth_request is a separate editor action, not part of a run),
    # and rewrite_loopback_url — that maps localhost onto a container-internal
    # host, which would be actively wrong in a script running on the user's own
    # machine.
    "rest_api": [
        ("node_editor.utils.data.get_api", "response_data_to_dataframe"),
        ("node_editor.utils.data.get_api", "_response_data_to_dataframe"),
        ("node_editor.utils.miscellaneous.rest_api", "REQUEST_TIMEOUT_MS"),
        ("node_editor.utils.miscellaneous.rest_api", "METHODS_WITH_BODY"),
        ("node_editor.utils.miscellaneous.rest_api", "VALID_METHODS"),
        ("node_editor.utils.miscellaneous.rest_api", "_normalize_method"),
        ("node_editor.utils.miscellaneous.rest_api", "_validate_url"),
        ("node_editor.utils.miscellaneous.rest_api", "_header_key_lower"),
        ("node_editor.utils.miscellaneous.rest_api", "_first_form_value"),
        ("node_editor.utils.miscellaneous.rest_api", "_coerce_dict"),
        ("node_editor.utils.miscellaneous.rest_api", "_coerce_list"),
        ("node_editor.utils.miscellaneous.rest_api", "_pairs_to_dict"),
        ("node_editor.utils.miscellaneous.rest_api", "_set_header_if_absent"),
        ("node_editor.utils.miscellaneous.rest_api", "_normalize_upstream_body_format"),
        ("node_editor.utils.miscellaneous.rest_api", "_format_upstream_json_body"),
        ("node_editor.utils.miscellaneous.rest_api", "_basic_auth_header"),
        ("node_editor.utils.miscellaneous.rest_api", "_apply_auth"),
        ("node_editor.utils.miscellaneous.rest_api", "_parse_response_body"),
        ("node_editor.utils.miscellaneous.rest_api", "_response_body_to_dataframe"),
    ],
    "condition_router": [
        ("node_editor.utils.miscellaneous.condition_router", "_pick"),
        ("node_editor.utils.miscellaneous.condition_router", "_OPERATOR_ALIASES"),
        ("node_editor.utils.miscellaneous.condition_router", "_SUPPORTED_OPS"),
        ("node_editor.utils.miscellaneous.condition_router", "_AGGREGATES"),
        ("node_editor.utils.miscellaneous.condition_router", "normalize_router_operator"),
        ("node_editor.utils.miscellaneous.condition_router", "_try_parse_number"),
        ("node_editor.utils.miscellaneous.condition_router", "_is_bool"),
        ("node_editor.utils.miscellaneous.condition_router", "_compare_booleans"),
        ("node_editor.utils.miscellaneous.condition_router", "_apply_ordered_op"),
        ("node_editor.utils.miscellaneous.condition_router", "_series_as_bool"),
        ("node_editor.utils.miscellaneous.condition_router", "resolve_column_value"),
        ("node_editor.utils.miscellaneous.condition_router", "evaluate_condition"),
    ],
    # Everything clustering.py needs to fit clusters and score them. The three
    # functions of its compute path that are NOT here — _find_upstream_ml_config,
    # _resolve_feature_columns and execute_clustering — are the only ones that
    # take a NodeItem, and they're re-expressed in _EXTRA_SOURCE below against a
    # plain list of upstream feature names instead. (An annotation referencing
    # NodeItem would also fail outright: the export has no `from __future__ import
    # annotations`, so annotations are evaluated at def time.)
    "clustering": [
        ("node_editor.utils.machine_learning.clustering", "_ALGORITHMS"),
        ("node_editor.utils.machine_learning.clustering", "_LINKAGE_TYPES"),
        ("node_editor.utils.machine_learning.clustering", "_DBSCAN_METRICS"),
        ("node_editor.utils.machine_learning.clustering", "_KMEANS_ALGORITHMS"),
        ("node_editor.utils.machine_learning.clustering", "_DEFAULT_KMEANS_ALGORITHM"),
        ("node_editor.utils.machine_learning.clustering", "_DEFAULT_RANDOM_STATE"),
        ("node_editor.utils.machine_learning.clustering", "_DEFAULT_N_CLUSTERS"),
        ("node_editor.utils.machine_learning.clustering", "_DEFAULT_CLUSTER_COLUMN"),
        ("node_editor.utils.machine_learning.clustering", "_pick"),
        ("node_editor.utils.machine_learning.clustering", "_truthy"),
        ("node_editor.utils.machine_learning.clustering", "_json_safe"),
        ("node_editor.utils.machine_learning.clustering", "_int_param"),
        ("node_editor.utils.machine_learning.clustering", "_float_param"),
        ("node_editor.utils.machine_learning.clustering", "_parse_column_list"),
        ("node_editor.utils.machine_learning.clustering", "_normalize_algorithm"),
        ("node_editor.utils.machine_learning.clustering", "_id_column"),
        ("node_editor.utils.machine_learning.clustering", "_ignored_columns"),
        ("node_editor.utils.machine_learning.clustering", "_passthrough_columns"),
        ("node_editor.utils.machine_learning.clustering", "_numeric_feature_columns"),
        ("node_editor.utils.machine_learning.clustering", "_feature_matrix"),
        ("node_editor.utils.machine_learning.clustering", "_scale_matrix"),
        ("node_editor.utils.machine_learning.clustering", "_normalize_kmeans_algorithm"),
        ("node_editor.utils.machine_learning.clustering", "_build_clusterer"),
        ("node_editor.utils.machine_learning.clustering", "_cluster_label_name"),
        ("node_editor.utils.machine_learning.clustering", "_cluster_sizes"),
        ("node_editor.utils.machine_learning.clustering", "_extract_cluster_centers"),
        ("node_editor.utils.machine_learning.clustering", "_compute_cluster_metrics"),
        ("node_editor.utils.machine_learning.clustering", "_cluster_config_from_form"),
    ],
    # feature_select.py's schema path. The node deliberately performs no row
    # transform — it validates the modeling schema and emits ml_config — so the
    # export's job is to produce the real ml_config, not just restate the raw
    # form fields. Both of its data-dependent results need the dataframe and so
    # cannot be resolved at export time: task_type "auto" is inferred from the
    # target's own values (_detect_task_type), and selected_features with no
    # explicit list is every column except target/passthrough/ignored.
    # NodeItem-bound (_find_upstream_ml_config, _resolve_target_column,
    # _resolve_task_type_for_schema, _ml_config_from_form,
    # execute_feature_schema) is re-expressed in _EXTRA_SOURCE.
    "feature_select": [
        ("node_editor.utils.machine_learning.feature_select", "_TASK_TYPES"),
        ("node_editor.utils.machine_learning.feature_select", "_pick"),
        ("node_editor.utils.machine_learning.feature_select", "_json_safe"),
        ("node_editor.utils.machine_learning.feature_select", "_normalize_task_type"),
        ("node_editor.utils.machine_learning.feature_select", "_parse_column_list"),
        ("node_editor.utils.machine_learning.feature_select", "_explicit_feature_columns"),
        ("node_editor.utils.machine_learning.feature_select", "_id_column"),
        ("node_editor.utils.machine_learning.feature_select", "_ignored_columns"),
        ("node_editor.utils.machine_learning.feature_select", "_passthrough_columns"),
        ("node_editor.utils.machine_learning.feature_select", "_schema_feature_columns"),
        ("node_editor.utils.machine_learning.feature_select", "_detect_task_type"),
        ("node_editor.utils.machine_learning.feature_select", "_normalize_target_series"),
        ("node_editor.utils.machine_learning.feature_select", "_validate_schema_columns"),
    ],
    # train.py's fit path. Only _find_upstream_ml_config, _resolve_target_column,
    # _resolve_feature_columns and execute_train touch a NodeItem; they're
    # re-expressed in _EXTRA_SOURCE against a plain ml_config dict. The fitted
    # model becomes a script variable instead of a LightGBM .txt Document, and
    # the training-curve figure is left out for the same reason clustering's PCA
    # scatter is — it's editor-canvas chrome, not pipeline output.
    "train": [
        ("node_editor.utils.machine_learning.train", "_TASK_TYPES"),
        ("node_editor.utils.machine_learning.train", "_DEFAULT_HYPERPARAMS"),
        ("node_editor.utils.machine_learning.train", "_pick"),
        ("node_editor.utils.machine_learning.train", "_truthy"),
        ("node_editor.utils.machine_learning.train", "_json_safe"),
        ("node_editor.utils.machine_learning.train", "_normalize_task_type"),
        ("node_editor.utils.machine_learning.train", "_float_param"),
        ("node_editor.utils.machine_learning.train", "_int_param"),
        ("node_editor.utils.machine_learning.train", "_prepare_xy"),
        ("node_editor.utils.machine_learning.train", "_hyperparameters"),
        ("node_editor.utils.machine_learning.train", "_build_model"),
        ("node_editor.utils.machine_learning.train", "_eval_history_summary"),
    ],
    # feature_rank.py's importance path. Its Django surface is entirely about
    # FINDING the model — _load_booster reads a Wagtail Document, and
    # _connected_source_node / _resolve_model_context walk NodeItems and
    # Connections to decide which one. In an export the Train step's estimator
    # is already in scope, so all of that drops out and only the ranking logic
    # is embedded. The horizontal bar chart is left out for the same reason
    # clustering's PCA scatter is: the ranked table is the data.
    "feature_rank": [
        ("node_editor.utils.machine_learning.feature_rank", "_IMPORTANCE_TYPES"),
        ("node_editor.utils.machine_learning.feature_rank", "_IMPORTANCE_LABELS"),
        ("node_editor.utils.machine_learning.feature_rank", "_pick"),
        ("node_editor.utils.machine_learning.feature_rank", "_truthy"),
        ("node_editor.utils.machine_learning.feature_rank", "_json_safe"),
        ("node_editor.utils.machine_learning.feature_rank", "_normalize_importance_type"),
        ("node_editor.utils.machine_learning.feature_rank", "_resolve_importance_type"),
        ("node_editor.utils.machine_learning.feature_rank", "_int_param"),
        ("node_editor.utils.machine_learning.feature_rank", "_resolve_ignore_zero"),
        ("node_editor.utils.machine_learning.feature_rank", "_resolve_feature_names"),
        ("node_editor.utils.machine_learning.feature_rank", "_ranked_importance"),
    ],
    "split_data": [
        ("node_editor.utils.machine_learning.split_data", "_pick"),
        ("node_editor.utils.machine_learning.split_data", "_truthy"),
        ("node_editor.utils.machine_learning.split_data", "_parse_fraction_or_percent"),
        ("node_editor.utils.machine_learning.split_data", "_normalize_test_size"),
        ("node_editor.utils.machine_learning.split_data", "_normalize_train_size"),
        ("node_editor.utils.machine_learning.split_data", "_detect_task_type"),
        ("node_editor.utils.machine_learning.split_data", "_stratify_class_check"),
    ],
    # The whole of text_loader.py except its four Wagtail-coupled names
    # (document_extension, preview_dataframe, write_parquet_document and the
    # text_loader handler itself). Extraction is the part an export must not
    # paraphrase: "which bytes become which string" is where a hand-written
    # export drifts silently — a docx whose tables are dropped, or a PDF whose
    # form feeds survive into a downstream prompt, still produces a plausible
    # table, just not the one the live node produced.
    "text_loader": [
        ("node_editor.utils.text_ai.text_loader", "SUPPORTED_EXTENSIONS"),
        ("node_editor.utils.text_ai.text_loader", "SPLIT_MODES"),
        ("node_editor.utils.text_ai.text_loader", "DEFAULT_SPLIT_MODE"),
        ("node_editor.utils.text_ai.text_loader", "DEFAULT_CHUNK_SIZE"),
        ("node_editor.utils.text_ai.text_loader", "DEFAULT_CHUNK_OVERLAP"),
        ("node_editor.utils.text_ai.text_loader", "MIN_CHUNK_SIZE"),
        ("node_editor.utils.text_ai.text_loader", "MAX_CHUNK_SIZE"),
        ("node_editor.utils.text_ai.text_loader", "OUTPUT_COLUMNS"),
        ("node_editor.utils.text_ai.text_loader", "_Page"),
        ("node_editor.utils.text_ai.text_loader", "_PARAGRAPH_BREAK"),
        ("node_editor.utils.text_ai.text_loader", "_WORD"),
        ("node_editor.utils.text_ai.text_loader", "TextLoaderError"),
        ("node_editor.utils.text_ai.text_loader", "normalize_text"),
        ("node_editor.utils.text_ai.text_loader", "count_words"),
        ("node_editor.utils.text_ai.text_loader", "extract_txt"),
        ("node_editor.utils.text_ai.text_loader", "_LINE_PADDING"),
        ("node_editor.utils.text_ai.text_loader", "_collapse_layout_padding"),
        ("node_editor.utils.text_ai.text_loader", "_pdf_page_text"),
        ("node_editor.utils.text_ai.text_loader", "extract_pdf"),
        ("node_editor.utils.text_ai.text_loader", "_docx_table_text"),
        ("node_editor.utils.text_ai.text_loader", "extract_docx"),
        ("node_editor.utils.text_ai.text_loader", "EXTRACTORS"),
        ("node_editor.utils.text_ai.text_loader", "resolve_split_mode"),
        ("node_editor.utils.text_ai.text_loader", "resolve_chunk_settings"),
        ("node_editor.utils.text_ai.text_loader", "chunk_text"),
        ("node_editor.utils.text_ai.text_loader", "split_pages"),
        ("node_editor.utils.text_ai.text_loader", "_as_bool"),
        ("node_editor.utils.text_ai.text_loader", "build_dataframe"),
    ],
    # text_cleaner is pure regex + unicodedata over a dataframe, so almost the
    # whole module embeds as-is. Only its Document/NodeItem plumbing is left
    # out. Embedding rather than paraphrasing matters more here than anywhere:
    # the operations run in a fixed order for reasons that are invisible in the
    # output (see the module docstring), and an export that re-expressed them
    # as a list of pandas .str calls would silently apply them in whatever
    # order the emitter happened to write.
    "text_cleaner": [
        ("node_editor.utils.text_ai.text_cleaner", "EXECUTION_ORDER"),
        ("node_editor.utils.text_ai.text_cleaner", "OPERATIONS"),
        ("node_editor.utils.text_ai.text_cleaner", "OUTPUT_MODES"),
        ("node_editor.utils.text_ai.text_cleaner", "DEFAULT_OUTPUT_MODE"),
        ("node_editor.utils.text_ai.text_cleaner", "DEFAULT_OUTPUT_SUFFIX"),
        ("node_editor.utils.text_ai.text_cleaner", "_HTML_COMMENT"),
        ("node_editor.utils.text_ai.text_cleaner", "_HTML_SCRIPT_STYLE"),
        ("node_editor.utils.text_ai.text_cleaner", "_HTML_TAG"),
        ("node_editor.utils.text_ai.text_cleaner", "_URL"),
        ("node_editor.utils.text_ai.text_cleaner", "_EMAIL"),
        ("node_editor.utils.text_ai.text_cleaner", "_EMOJI"),
        ("node_editor.utils.text_ai.text_cleaner", "_INTRA_WORD_APOSTROPHE"),
        ("node_editor.utils.text_ai.text_cleaner", "_HORIZONTAL_SPACE"),
        ("node_editor.utils.text_ai.text_cleaner", "_TRAILING_SPACE"),
        ("node_editor.utils.text_ai.text_cleaner", "STOPWORDS_EN"),
        ("node_editor.utils.text_ai.text_cleaner", "TextCleanerError"),
        ("node_editor.utils.text_ai.text_cleaner", "remove_html"),
        ("node_editor.utils.text_ai.text_cleaner", "normalize_unicode"),
        ("node_editor.utils.text_ai.text_cleaner", "remove_urls"),
        ("node_editor.utils.text_ai.text_cleaner", "remove_emails"),
        ("node_editor.utils.text_ai.text_cleaner", "remove_emojis"),
        ("node_editor.utils.text_ai.text_cleaner", "strip_accents"),
        ("node_editor.utils.text_ai.text_cleaner", "lowercase"),
        ("node_editor.utils.text_ai.text_cleaner", "remove_punctuation"),
        ("node_editor.utils.text_ai.text_cleaner", "remove_special_characters"),
        ("node_editor.utils.text_ai.text_cleaner", "remove_stopwords"),
        ("node_editor.utils.text_ai.text_cleaner", "collapse_spaces"),
        ("node_editor.utils.text_ai.text_cleaner", "normalize_whitespace"),
        ("node_editor.utils.text_ai.text_cleaner", "_SIMPLE_OPERATIONS"),
        ("node_editor.utils.text_ai.text_cleaner", "clean_text"),
        ("node_editor.utils.text_ai.text_cleaner", "_as_bool"),
        ("node_editor.utils.text_ai.text_cleaner", "_name_list"),
        ("node_editor.utils.text_ai.text_cleaner", "resolve_operations"),
        ("node_editor.utils.text_ai.text_cleaner", "resolve_stopwords"),
        ("node_editor.utils.text_ai.text_cleaner", "text_like_columns"),
        ("node_editor.utils.text_ai.text_cleaner", "resolve_target_columns"),
        ("node_editor.utils.text_ai.text_cleaner", "resolve_output"),
        ("node_editor.utils.text_ai.text_cleaner", "_clean_series"),
        ("node_editor.utils.text_ai.text_cleaner", "_measure"),
        ("node_editor.utils.text_ai.text_cleaner", "apply_text_cleaner"),
    ],
    # The whole tokenizer bar its Document/NodeItem plumbing. The BPE half is
    # the reason this is embedded rather than paraphrased: the merge table is
    # learned from the data, and a re-implementation that broke ties differently
    # would segment the same corpus differently from the live node while looking
    # perfectly reasonable.
    "tokenizer": [
        ("node_editor.utils.text_ai.tokenizer", "MODES"),
        ("node_editor.utils.text_ai.tokenizer", "DEFAULT_MODE"),
        ("node_editor.utils.text_ai.tokenizer", "OUTPUT_MODES"),
        ("node_editor.utils.text_ai.tokenizer", "DEFAULT_OUTPUT_MODE"),
        ("node_editor.utils.text_ai.tokenizer", "DEFAULT_OUTPUT_COLUMN"),
        ("node_editor.utils.text_ai.tokenizer", "DEFAULT_ROW_TOKEN_COLUMN"),
        ("node_editor.utils.text_ai.tokenizer", "DEFAULT_NUM_MERGES"),
        ("node_editor.utils.text_ai.tokenizer", "MIN_NUM_MERGES"),
        ("node_editor.utils.text_ai.tokenizer", "MAX_NUM_MERGES"),
        ("node_editor.utils.text_ai.tokenizer", "MAX_TRAINING_WORDS"),
        ("node_editor.utils.text_ai.tokenizer", "TOP_TOKEN_COUNT"),
        ("node_editor.utils.text_ai.tokenizer", "_END_OF_WORD"),
        ("node_editor.utils.text_ai.tokenizer", "_WORD"),
        ("node_editor.utils.text_ai.tokenizer", "_WORD_OR_PUNCT"),
        ("node_editor.utils.text_ai.tokenizer", "_SENTENCE_BOUNDARY"),
        ("node_editor.utils.text_ai.tokenizer", "_ABBREVIATIONS"),
        ("node_editor.utils.text_ai.tokenizer", "TokenizerError"),
        ("node_editor.utils.text_ai.tokenizer", "tokenize_words"),
        ("node_editor.utils.text_ai.tokenizer", "_ends_with_abbreviation"),
        ("node_editor.utils.text_ai.tokenizer", "tokenize_sentences"),
        ("node_editor.utils.text_ai.tokenizer", "tokenize_characters"),
        ("node_editor.utils.text_ai.tokenizer", "_merge_pair"),
        ("node_editor.utils.text_ai.tokenizer", "learn_bpe"),
        ("node_editor.utils.text_ai.tokenizer", "apply_bpe"),
        ("node_editor.utils.text_ai.tokenizer", "train_subword_model"),
        ("node_editor.utils.text_ai.tokenizer", "tokenize_subwords"),
        ("node_editor.utils.text_ai.tokenizer", "_as_bool"),
        ("node_editor.utils.text_ai.tokenizer", "resolve_mode"),
        ("node_editor.utils.text_ai.tokenizer", "resolve_output_mode"),
        ("node_editor.utils.text_ai.tokenizer", "resolve_num_merges"),
        ("node_editor.utils.text_ai.tokenizer", "text_like_columns"),
        ("node_editor.utils.text_ai.tokenizer", "resolve_text_column"),
        ("node_editor.utils.text_ai.tokenizer", "build_tokenizer"),
        ("node_editor.utils.text_ai.tokenizer", "_explode_to_rows"),
        ("node_editor.utils.text_ai.tokenizer", "apply_tokenizer"),
    ],
    # Including the spaCy pipeline load. It reads a model package off the local
    # disk — not NodeItem/Document I/O, and not a service — so an exported
    # script reproduces the live node's vectors exactly, given the same model
    # installed. The model-missing message is embedded with it, because a
    # script that fails on a machine without en_core_web_md should say the same
    # installable thing the node says.
    "text_embedding": [
        ("node_editor.utils.text_ai.text_embedding", "PROVIDERS"),
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_PROVIDER"),
        ("node_editor.utils.text_ai.text_embedding", "SPACY_MODELS"),
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_SPACY_MODEL"),
        ("node_editor.utils.text_ai.text_embedding", "_MODEL_NAME"),
        ("node_editor.utils.text_ai.text_embedding", "POOLINGS"),
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_POOLING"),
        ("node_editor.utils.text_ai.text_embedding", "_KEEP_PIPES"),
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_DIMENSIONS"),
        ("node_editor.utils.text_ai.text_embedding", "MIN_DIMENSIONS"),
        ("node_editor.utils.text_ai.text_embedding", "MAX_DIMENSIONS"),
        ("node_editor.utils.text_ai.text_embedding", "OUTPUT_MODES"),
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_OUTPUT_MODE"),
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_OUTPUT_COLUMN"),
        ("node_editor.utils.text_ai.text_embedding", "EMBED_BATCH_SIZE"),
        ("node_editor.utils.text_ai.text_embedding", "MAX_TEXT_CHARS"),
        ("node_editor.utils.text_ai.text_embedding", "MAX_DIMENSION_COLUMNS"),
        ("node_editor.utils.text_ai.text_embedding", "SIMILAR_PAIR_ROW_LIMIT"),
        ("node_editor.utils.text_ai.text_embedding", "SIMILAR_PAIR_COUNT"),
        ("node_editor.utils.text_ai.text_embedding", "SIMILAR_PAIR_TEXT_CHARS"),
        ("node_editor.utils.text_ai.text_embedding", "TextEmbeddingError"),
        ("node_editor.utils.text_ai.text_embedding", "_as_bool"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_provider"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_spacy_model"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_pooling"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_dimensions"),
        ("node_editor.utils.text_ai.text_embedding", "text_like_columns"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_text_column"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_output_mode"),
        ("node_editor.utils.text_ai.text_embedding", "l2_normalize"),
        ("node_editor.utils.text_ai.text_embedding", "resize_matrix"),
        ("node_editor.utils.text_ai.text_embedding", "most_similar_pairs"),
        ("node_editor.utils.text_ai.text_embedding", "embed_with_tfidf"),
        ("node_editor.utils.text_ai.text_embedding", "_MODEL_CACHE"),
        ("node_editor.utils.text_ai.text_embedding", "load_spacy_model"),
        ("node_editor.utils.text_ai.text_embedding", "_pool_document"),
        ("node_editor.utils.text_ai.text_embedding", "embed_with_spacy"),
        ("node_editor.utils.text_ai.text_embedding", "_attach_vectors"),
        ("node_editor.utils.text_ai.text_embedding", "apply_text_embedding"),
    ],
    # Both methods embed cleanly: spaCy's blank tokenizer needs no model
    # download and sklearn refits the tiny example set in milliseconds, so the
    # exported script classifies exactly as the live node does with nothing
    # stored between them.
    "text_classification": [
        ("node_editor.utils.text_ai.text_classification", "METHODS"),
        ("node_editor.utils.text_ai.text_classification", "DEFAULT_METHOD"),
        ("node_editor.utils.text_ai.text_classification", "CLASSIFICATION_TYPES"),
        ("node_editor.utils.text_ai.text_classification", "DEFAULT_CLASSIFICATION_TYPE"),
        ("node_editor.utils.text_ai.text_classification", "DEFAULT_OUTPUT_COLUMN"),
        ("node_editor.utils.text_ai.text_classification", "DEFAULT_FALLBACK_LABEL"),
        ("node_editor.utils.text_ai.text_classification", "DEFAULT_MULTILABEL_THRESHOLD"),
        ("node_editor.utils.text_ai.text_classification", "MIN_EXAMPLES_PER_LABEL"),
        ("node_editor.utils.text_ai.text_classification", "SAMPLE_TEXT_CHARS"),
        ("node_editor.utils.text_ai.text_classification", "TextClassificationError"),
        ("node_editor.utils.text_ai.text_classification", "_as_bool"),
        ("node_editor.utils.text_ai.text_classification", "_string_list"),
        ("node_editor.utils.text_ai.text_classification", "resolve_method"),
        ("node_editor.utils.text_ai.text_classification", "resolve_classification_type"),
        ("node_editor.utils.text_ai.text_classification", "resolve_threshold"),
        ("node_editor.utils.text_ai.text_classification", "resolve_min_confidence"),
        ("node_editor.utils.text_ai.text_classification", "resolve_labels"),
        ("node_editor.utils.text_ai.text_classification", "text_like_columns"),
        ("node_editor.utils.text_ai.text_classification", "resolve_text_column"),
        ("node_editor.utils.text_ai.text_classification", "build_keyword_matcher"),
        ("node_editor.utils.text_ai.text_classification", "score_with_keywords"),
        ("node_editor.utils.text_ai.text_classification", "build_example_classifier"),
        ("node_editor.utils.text_ai.text_classification", "score_with_examples"),
        ("node_editor.utils.text_ai.text_classification", "assign_from_scores"),
        ("node_editor.utils.text_ai.text_classification", "build_sample"),
        ("node_editor.utils.text_ai.text_classification", "apply_text_classification"),
    ],
    # The lexicon and the rules travel together. A paraphrased export would be
    # worse here than anywhere: the calibration constants, the negation scale
    # and the contrast weights only give the same labels as the live node if
    # they are the same numbers.
    "sentiment_analysis": [
        ("node_editor.utils.text_ai.sentiment_analysis", "SCALES"),
        ("node_editor.utils.text_ai.sentiment_analysis", "DEFAULT_SCALE"),
        ("node_editor.utils.text_ai.sentiment_analysis", "THREE_LABELS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "FIVE_LABELS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "DEFAULT_OUTPUT_COLUMN"),
        ("node_editor.utils.text_ai.sentiment_analysis", "DEFAULT_NEUTRAL_BAND"),
        ("node_editor.utils.text_ai.sentiment_analysis", "DEFAULT_STRONG_BAND"),
        ("node_editor.utils.text_ai.sentiment_analysis", "DEFAULT_SPACY_MODEL"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_MODEL_NAME"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_SQUASH_ALPHA"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_NEGATION_SCALE"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_CAPS_BOOST"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_EXCLAMATION_BOOST"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_MAX_EXCLAMATIONS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_PRE_CONTRAST"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_POST_CONTRAST"),
        ("node_editor.utils.text_ai.sentiment_analysis", "MAX_TEXT_CHARS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "SAMPLE_TEXT_CHARS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "TOP_TERM_COUNT"),
        ("node_editor.utils.text_ai.sentiment_analysis", "SentimentAnalysisError"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_lexicon"),
        ("node_editor.utils.text_ai.sentiment_analysis", "SENTIMENT_LEXICON"),
        ("node_editor.utils.text_ai.sentiment_analysis", "INTENSIFIERS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_LEXICAL_NEGATORS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_CONTRAST_WORDS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_MODIFIER_DEPS"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_as_bool"),
        ("node_editor.utils.text_ai.sentiment_analysis", "resolve_scale"),
        ("node_editor.utils.text_ai.sentiment_analysis", "resolve_band"),
        ("node_editor.utils.text_ai.sentiment_analysis", "resolve_spacy_model"),
        ("node_editor.utils.text_ai.sentiment_analysis", "resolve_lexicon"),
        ("node_editor.utils.text_ai.sentiment_analysis", "text_like_columns"),
        ("node_editor.utils.text_ai.sentiment_analysis", "resolve_text_column"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_MODEL_CACHE"),
        ("node_editor.utils.text_ai.sentiment_analysis", "load_spacy_model"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_is_negated"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_intensity"),
        ("node_editor.utils.text_ai.sentiment_analysis", "_contrast_index"),
        ("node_editor.utils.text_ai.sentiment_analysis", "score_document"),
        ("node_editor.utils.text_ai.sentiment_analysis", "squash"),
        ("node_editor.utils.text_ai.sentiment_analysis", "label_for"),
        ("node_editor.utils.text_ai.sentiment_analysis", "confidence_for"),
        ("node_editor.utils.text_ai.sentiment_analysis", "analyse_texts"),
        ("node_editor.utils.text_ai.sentiment_analysis", "build_sample"),
        ("node_editor.utils.text_ai.sentiment_analysis", "apply_sentiment_analysis"),
    ],
    # Pulls Text Embedding's spaCy path in alongside its own code, because that
    # is where the query vector comes from. An export that embedded the query
    # with its own copy of that logic would be one refactor away from scoring
    # against a space the corpus is not in.
    "similarity_search": [
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_SPACY_MODEL"),
        ("node_editor.utils.text_ai.text_embedding", "SPACY_MODELS"),
        ("node_editor.utils.text_ai.text_embedding", "POOLINGS"),
        ("node_editor.utils.text_ai.text_embedding", "DEFAULT_POOLING"),
        ("node_editor.utils.text_ai.text_embedding", "_MODEL_NAME"),
        ("node_editor.utils.text_ai.text_embedding", "_KEEP_PIPES"),
        ("node_editor.utils.text_ai.text_embedding", "MAX_TEXT_CHARS"),
        ("node_editor.utils.text_ai.text_embedding", "EMBED_BATCH_SIZE"),
        ("node_editor.utils.text_ai.text_embedding", "TextEmbeddingError"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_spacy_model"),
        ("node_editor.utils.text_ai.text_embedding", "resolve_pooling"),
        ("node_editor.utils.text_ai.text_embedding", "l2_normalize"),
        ("node_editor.utils.text_ai.text_embedding", "resize_matrix"),
        ("node_editor.utils.text_ai.text_embedding", "_MODEL_CACHE"),
        ("node_editor.utils.text_ai.text_embedding", "load_spacy_model"),
        ("node_editor.utils.text_ai.text_embedding", "_pool_document"),
        ("node_editor.utils.text_ai.text_embedding", "embed_with_spacy"),
        ("node_editor.utils.text_ai.similarity_search", "METRICS"),
        ("node_editor.utils.text_ai.similarity_search", "DEFAULT_METRIC"),
        ("node_editor.utils.text_ai.similarity_search", "DEFAULT_TOP_K"),
        ("node_editor.utils.text_ai.similarity_search", "MAX_TOP_K"),
        ("node_editor.utils.text_ai.similarity_search", "DEFAULT_OUTPUT_COLUMN"),
        ("node_editor.utils.text_ai.similarity_search", "DEFAULT_RANK_COLUMN"),
        ("node_editor.utils.text_ai.similarity_search", "COMPARABLE_PROVIDERS"),
        ("node_editor.utils.text_ai.similarity_search", "SAMPLE_TEXT_CHARS"),
        ("node_editor.utils.text_ai.similarity_search", "SimilaritySearchError"),
        ("node_editor.utils.text_ai.similarity_search", "_as_bool"),
        ("node_editor.utils.text_ai.similarity_search", "resolve_query"),
        ("node_editor.utils.text_ai.similarity_search", "resolve_metric"),
        ("node_editor.utils.text_ai.similarity_search", "resolve_top_k"),
        ("node_editor.utils.text_ai.similarity_search", "resolve_min_similarity"),
        ("node_editor.utils.text_ai.similarity_search", "text_like_columns"),
        ("node_editor.utils.text_ai.similarity_search", "resolve_text_column"),
        ("node_editor.utils.text_ai.similarity_search", "resolve_vector_column"),
        ("node_editor.utils.text_ai.similarity_search", "parse_vector_column"),
        ("node_editor.utils.text_ai.similarity_search", "embed_texts"),
        ("node_editor.utils.text_ai.similarity_search", "score_against"),
        ("node_editor.utils.text_ai.similarity_search", "apply_similarity_search"),
    ],
    "ner": [
        ("node_editor.utils.text_ai.ner", "SPACY_MODELS"),
        ("node_editor.utils.text_ai.ner", "DEFAULT_SPACY_MODEL"),
        ("node_editor.utils.text_ai.ner", "_MODEL_NAME"),
        ("node_editor.utils.text_ai.ner", "_KEEP_PIPES"),
        ("node_editor.utils.text_ai.ner", "LABEL_NAMES"),
        ("node_editor.utils.text_ai.ner", "ENTITY_TYPES"),
        ("node_editor.utils.text_ai.ner", "DEFAULT_ENTITY_TYPES"),
        ("node_editor.utils.text_ai.ner", "OUTPUT_MODES"),
        ("node_editor.utils.text_ai.ner", "DEFAULT_OUTPUT_MODE"),
        ("node_editor.utils.text_ai.ner", "DEFAULT_COLUMN_PREFIX"),
        ("node_editor.utils.text_ai.ner", "DEFAULT_ANNOTATED_COLUMN"),
        ("node_editor.utils.text_ai.ner", "COUNT_COLUMN"),
        ("node_editor.utils.text_ai.ner", "VALUE_SEPARATOR"),
        ("node_editor.utils.text_ai.ner", "NER_BATCH_SIZE"),
        ("node_editor.utils.text_ai.ner", "MAX_TEXT_CHARS"),
        ("node_editor.utils.text_ai.ner", "TOP_ENTITY_COUNT"),
        ("node_editor.utils.text_ai.ner", "SAMPLE_ROW_COUNT"),
        ("node_editor.utils.text_ai.ner", "SAMPLE_TEXT_CHARS"),
        ("node_editor.utils.text_ai.ner", "DEFAULT_CASE_SENSITIVE"),
        ("node_editor.utils.text_ai.ner", "NERError"),
        ("node_editor.utils.text_ai.ner", "_as_bool"),
        ("node_editor.utils.text_ai.ner", "resolve_spacy_model"),
        ("node_editor.utils.text_ai.ner", "resolve_output_mode"),
        ("node_editor.utils.text_ai.ner", "resolve_entity_types"),
        ("node_editor.utils.text_ai.ner", "resolve_extra_entities"),
        ("node_editor.utils.text_ai.ner", "text_like_columns"),
        ("node_editor.utils.text_ai.ner", "resolve_text_column"),
        ("node_editor.utils.text_ai.ner", "canonical_type"),
        ("node_editor.utils.text_ai.ner", "_MODEL_CACHE"),
        ("node_editor.utils.text_ai.ner", "load_spacy_model"),
        ("node_editor.utils.text_ai.ner", "build_phrase_matcher"),
        ("node_editor.utils.text_ai.ner", "entities_in"),
        ("node_editor.utils.text_ai.ner", "annotate"),
        ("node_editor.utils.text_ai.ner", "read_documents"),
        ("node_editor.utils.text_ai.ner", "_entity_rows"),
        ("node_editor.utils.text_ai.ner", "_entity_columns"),
        ("node_editor.utils.text_ai.ner", "_annotated_column"),
        ("node_editor.utils.text_ai.ner", "apply_ner"),
    ],
    "save_document": [
        ("node_editor.utils.text_ai.save_document", "FORMATS"),
        ("node_editor.utils.text_ai.save_document", "DEFAULT_FORMAT"),
        ("node_editor.utils.text_ai.save_document", "EXTENSIONS"),
        ("node_editor.utils.text_ai.save_document", "DEFAULT_TEXT_COLUMN"),
        ("node_editor.utils.text_ai.save_document", "PAGE_MARGIN_MM"),
        ("node_editor.utils.text_ai.save_document", "BLOCK_TITLE"),
        ("node_editor.utils.text_ai.save_document", "BLOCK_HEADING"),
        ("node_editor.utils.text_ai.save_document", "BLOCK_BODY"),
        ("node_editor.utils.text_ai.save_document", "BLOCK_PAGE_BREAK"),
        ("node_editor.utils.text_ai.save_document", "TXT_PARAGRAPH_SEPARATOR"),
        ("node_editor.utils.text_ai.save_document", "_UNSAFE_FILENAME"),
        ("node_editor.utils.text_ai.save_document", "_PARAGRAPH_SPLIT"),
        ("node_editor.utils.text_ai.save_document", "MAX_TEXT_CHARS"),
        ("node_editor.utils.text_ai.save_document", "SaveDocumentError"),
        ("node_editor.utils.text_ai.save_document", "_as_bool"),
        ("node_editor.utils.text_ai.save_document", "resolve_format"),
        ("node_editor.utils.text_ai.save_document", "resolve_file_stem"),
        ("node_editor.utils.text_ai.save_document", "text_like_columns"),
        ("node_editor.utils.text_ai.save_document", "resolve_text_column"),
        ("node_editor.utils.text_ai.save_document", "resolve_heading_column"),
        ("node_editor.utils.text_ai.save_document", "split_paragraphs"),
        ("node_editor.utils.text_ai.save_document", "document_blocks"),
        ("node_editor.utils.text_ai.save_document", "render_txt"),
        ("node_editor.utils.text_ai.save_document", "_pdf_markup"),
        ("node_editor.utils.text_ai.save_document", "render_pdf"),
        ("node_editor.utils.text_ai.save_document", "render_docx"),
        ("node_editor.utils.text_ai.save_document", "build_document"),
    ],
}

# node type -> modular spec, for nodes whose real implementation is a fixed
# entry point (or a short menu of them) plus a handful of independent
# per-step handlers. A single cleaning node using only "duplicates" has no
# business dragging in the text-clean/outlier/value-mapping/validation
# machinery it never calls, and a filter comparing text has no business
# dragging in the numeric one — "core" is always embedded, "steps" are
# embedded only for the names actually active on this plan's node(s) (see
# emitters.py's _step_helper_key/_step_helper_selector).
_MODULAR_SPECS: Dict[str, dict] = {
    # predict.py's scoring path. Almost all of its Django surface —
    # _resolve_upstream_node_ids, _resolve_model_context, _find_train_context,
    # _resolve_preprocessor_file_id, _load_raw_inference_dataframe — exists to
    # work out WHICH node holds the model, the inference rows and the fitted
    # preprocessor. In an export the graph is already resolved, so those become
    # variables and only the scoring, label-decoding and output assembly is
    # embedded. lgb_inference is shared with the evaluation block.
    #
    # _predict_inference sends a regression model straight to booster.predict,
    # so the whole probability-shape layer belongs to classification — as does
    # the probability rounding, which _append_prediction_columns skips when
    # there is no proba matrix to round.
    "predict": {
        # What survives of predict.py once the scoring is written out: the
        # LightGBM probability-shape layer, shared with evaluation. Turning a
        # booster's raw output into labels and per-class probabilities is an
        # algorithm, not a setting; a regression model never reaches it.
        "module": "node_editor.utils.machine_learning.predict",
        "extra_modules": {
            'node_editor.utils.machine_learning.utils.lgb_inference': [
                "softmax", "booster_num_classes", "normalize_raw_scores",
                "binary_class_proba", "validate_binary_proba", "validate_multiclass_proba",
                "multiclass_class_proba", "classification_predict",
            ],
        },
        "core": [],
        "steps": {
            "scoring": [
                "softmax", "booster_num_classes", "normalize_raw_scores",
                "binary_class_proba", "validate_binary_proba", "validate_multiclass_proba",
                "multiclass_class_proba", "classification_predict",
            ],
            # Only for a node whose task type this export can't settle, where
            # run_predict has to decide at runtime.
            "runtime": [
                "_TASK_TYPES", "_PROBABILITY_DECIMAL_PLACES", "_round_probabilities",
                "_pick", "_json_safe", "_normalize_task_type",
                "_transform_inference_with_preprocessor", "_predict_inference",
                "_label_classes_from_artifact", "_decode_class_predictions",
                "_prediction_output_column", "_append_prediction_columns",
                "_prediction_stats",
            ],
        },
    },
    # evaluation.py's holdout-scoring path, plus the shared LightGBM inference
    # helpers it delegates prediction-shape handling to (lgb_inference is
    # entirely pure — no Django at all).
    #
    # Everything Django-shaped in evaluation.py is about LOCATING three things:
    # the model (_load_booster), the fitted preprocessor
    # (_resolve_preprocessor_file_id + _load_preprocessor_artifact) and the raw
    # holdout rows (_split_test_parquet_from_ancestors). In an export all three
    # are already variables, so that layer drops out and only the transform +
    # metric logic is embedded. The Plotly figures are left out for the same
    # reason clustering's PCA scatter is; note the confusion MATRIX itself
    # lives in metrics, so it survives — only the chart of it doesn't.
    #
    # run_evaluation then splits on task_type, and which side of that branch
    # runs is fixed by the Train node's own form (see emitters.py's
    # _train_task_type), so only one of the two travels: scoring a regression
    # model has no use for the whole probability-shape layer.
    "evaluation": {
        # What survives of evaluation.py once the scoring is written out: the
        # LightGBM probability-shape layer (lgb_inference is entirely pure — no
        # Django at all). Turning a booster's raw output into labels and
        # per-class probabilities is an algorithm, not a setting, so it stays a
        # named call; a regression model never reaches it.
        "module": "node_editor.utils.machine_learning.evaluation",
        "extra_modules": {
            'node_editor.utils.machine_learning.utils.lgb_inference': [
                "softmax", "booster_num_classes", "normalize_raw_scores",
                "binary_class_proba", "validate_binary_proba", "validate_multiclass_proba",
                "normalize_classification_proba", "binary_positive_scores",
                "multiclass_class_proba", "classification_predict",
            ],
        },
        "core": [],
        "steps": {
            "scoring": [
                "softmax", "booster_num_classes", "normalize_raw_scores",
                "binary_class_proba", "validate_binary_proba", "validate_multiclass_proba",
                "normalize_classification_proba", "binary_positive_scores",
                "multiclass_class_proba", "classification_predict",
            ],
            # Only for a node whose task type this export can't settle, where
            # run_evaluation has to decide at runtime.
            "runtime": [
                "_TASK_TYPES", "_AVERAGES", "_pick", "_json_safe", "_normalize_average",
                "_assert_artifact_leak_safe", "_task_type_from_train_config",
                "_target_from_train_config", "_encode_target_from_artifact",
                "_assemble_preprocessed_frame", "_transform_test_with_preprocessor",
                "_feature_names_from_train_config", "_prepare_xy",
                "_label_classes_from_artifact", "_resolve_evaluation_class_labels",
                "_classification_curve_metadata", "_classification_metrics",
                "_regression_metrics",
            ],
        },
    },
    # preprocess.py's fit path — the sklearn ColumnTransformer/Pipeline, the
    # per-column encoder map, VarianceThreshold, optional univariate
    # selection, target encoding, and the column mapping. Only two of its
    # compute-path functions touch Django: _find_upstream_ml_config (a
    # NodeItem walk) and execute_fit_preprocess itself, both re-expressed in
    # _EXTRA_SOURCE against a plain ml_config dict. The fitted artifact stays
    # a script variable instead of a joblib Document.
    #
    # Unlike the other modular types this one has no reducible form: what the
    # pipeline builds depends on which columns turn out to be numeric or
    # categorical, so the fit path is "core" and always travels. What the
    # form does decide is which of the two optional halves it can reach.
    "preprocess": {
        "module": "node_editor.utils.machine_learning.preprocess",
        # Nothing is unconditional. A node that writes its transformations out
        # needs at most the one estimator sklearn doesn't ship; only a
        # configuration this emitter can't reduce — univariate selection —
        # takes the whole fit path, and then it takes all of it.
        "core": [],
        "steps": {
            # The written-out path's only dependency: _build_encoder_step's
            # "label" branch is a transformer of preprocess.py's own.
            "label_encoder": ["_CategoricalLabelEncoder"],
            "runtime": [
                "_TASK_TYPES", "_NUMERIC_SCALERS", "_CATEGORICAL_ENCODERS", "_SCALER_CLASSES",
                "_SCORE_FUNCS", "_CLASSIFICATION_SCORES", "_REGRESSION_SCORES",
                "_MUTUAL_INFO_SCORES", "_DEFAULT_RANDOM_STATE", "_SELECTION_METHODS",
                "_SELECTION_SCOPE", "_SELECTION_LIMITATION",
                "_pick", "_truthy", "_json_safe",
                "_normalize_selection_method", "_normalize_random_state",
                "_target_for_scoring", "_resolve_score_func", "_build_feature_selector",
                "_feature_scores", "_apply_feature_selection",
                "_normalize_task_type", "_resolve_task_type", "_passthrough_columns",
                "_resolve_target_column", "_resolve_feature_columns", "_split_column_types",
                "_numeric_scaler", "_normalize_encoder_name", "_categorical_encoder",
                "_categorical_encoders_map", "_cat_transformer_name",
                "_match_categorical_source_column", "_build_encoder_step",
                "_build_categorical_pipeline_for_encoder", "_build_numeric_pipeline",
                "_build_fitting_pipeline", "_output_feature_names", "_build_column_mapping",
                "_encode_target", "_assemble_output_frame", "_build_ml_config",
                "_preprocess_config_from_form",
            ],
        },
    },
    "aggregation": {
        "module": "node_editor.utils.data.aggregation",
        # Nothing is unconditional: a grouped aggregation, however it is
        # configured, is written out as plain pandas. Only the two pieces
        # whose behaviour comes from the data rather than the form are kept.
        "core": [],
        "steps": {
            # pd.pivot_table's column layout depends on the values present,
            # and _flatten_columns names and de-duplicates whatever came out.
            "pivot": ["_OP_CANON", "_pick", "_normalize_op", "_flatten_columns", "_run_pivot"],
            # Whether a column can carry date buckets is a dtype question.
            "time_bucket": ["_dtype_label", "_validate_time_bucket_column"],
        },
        # Embedded only for a selector of None — a config the node rejects
        # (an unsupported operation, no rules, no group_by), where the raw
        # params go to the real run_aggregation so it raises the node's own
        # error. run_aggregation itself is the hand-written glue in
        # _EXTRA_SOURCE and travels with these.
        "fallback_only": [
            "_TIME_FREQ", "_OP_CANON", "_pick", "_truthy", "_is_pivot_mode",
            "_normalize_op", "_eval_custom_expression", "_apply_custom_expressions",
            "_flatten_columns", "_run_pivot", "_dtype_label",
            "_validate_time_bucket_column", "_build_named_aggs",
            "_run_groupby_agg", "_post_process",
        ],
    },
    "filter": {
        "module": "node_editor.utils.data.filter",
        # Nothing here is unconditional. A node whose conditions all reduced
        # to plain pandas gets no block at all (its emitter returns an empty
        # selector); one that compares against a value keeps only the
        # dtype-aware comparison that comparison needs.
        "core": [],
        "steps": {
            "equals": [
                "_series_as_string", "_try_parse_number", "_try_parse_datetime",
                "_numeric_equals_mask", "_compare_values_for_equals",
            ],
            "ordered": [
                "_series_as_string", "_try_parse_number", "_try_parse_datetime",
                "_apply_ordered_compare", "_mask_numeric_compare",
            ],
        },
        # Embedded only for a selector of None — a condition the emitter
        # declined to reduce, where the raw config goes to the real
        # apply_filter_pipeline so it raises the node's own error. Note
        # parse_filter_conditions is absent even here: the emitter runs the
        # real one at export time and bakes its result in, so no exported
        # script has ever called it.
        "fallback_only": [
            "_OPERATOR_ALIASES", "_SUPPORTED_OPS", "_COMPARISON_OPS_REQUIRING_VALUE",
            "normalize_filter_operator", "build_filter_mask", "apply_filter_pipeline",
        ],
    },
    "cleaning": {
        "module": "node_editor.utils.data.cleaning",
        "core": ["_coerce_bool", "_step_is_enabled", "_run_pipeline"],
        "steps": {
            "duplicates": ["_step_duplicates"],
            "missing_values": ["_step_missing_values"],
            "text_clean": [
                "_normalize_case_mode", "_column_name_list", "_string_like_columns",
                "_text_clean_target_columns", "_clean_text_series", "_step_text_clean",
            ],
            "column_names": ["_to_snake_case", "_step_column_names"],
            "outliers": ["_numeric_columns", "_iqr_mask", "_step_outliers"],
            "value_mapping": [
                "_string_like_columns", "_split_mapping_from", "_coerce_mapped_to",
                "_value_mapping_from_raw", "_value_mapping_to_raw", "_step_value_mapping",
            ],
            "validation": [
                "_validation_rule_kind", "_rule_mask_invalid", "_validation_rules_list",
                "_validation_invalid_action", "_step_validation",
            ],
        },
    },
    "schema_editor": {
        "module": "node_editor.utils.data.schema_editor",
        # Nothing is unconditional. execute_schema_editor's whole job —
        # version check, resolve, order, normalize, dispatch — is done at
        # export time, and six of the eight ops are then written out as plain
        # pandas, so a node that only renames and sorts carries no source at
        # all. Only cast and calculate keep a handler, because what they do
        # depends on the data rather than the config.
        "core": [],
        # Keys double as both the op map and the real _OP_HANDLERS keys —
        # order here is EXECUTION_ORDER's, purely for readable, stable output.
        # Every list repeats the small shared pieces (_coerce_bool/_strict/
        # _require_columns/SchemaOpError) its handler needs; _modular_helper_parts
        # de-duplicates them, so a narrow selector still gets exactly what it
        # calls and the full block gets one copy of each.
        "steps": {
            "add_rows": [
                "SchemaOpError", "_coerce_bool", "_strict", "_require_columns", "ADD_ROWS_LIMIT",
                "_column_kind", "_typed_value", "_extend_column", "_apply_add_rows",
            ],
            "rename": ["SchemaOpError", "_coerce_bool", "_strict", "_require_columns", "_apply_rename"],
            "drop": ["SchemaOpError", "_coerce_bool", "_strict", "_require_columns", "_apply_drop"],
            "duplicate": ["SchemaOpError", "_coerce_bool", "_strict", "_require_columns", "_apply_duplicate"],
            "cast": [
                "SchemaOpError", "_coerce_bool", "_strict", "_require_columns",
                "UI_DTYPE_ALIASES", "_map_ui_dtype", "_parse_bool_series",
                "_cast_series", "_apply_cast",
            ],
            "reorder": ["SchemaOpError", "_coerce_bool", "_strict", "_require_columns", "_apply_reorder"],
            "sort": ["SchemaOpError", "_coerce_bool", "_strict", "_require_columns", "_apply_sort"],
            "rank": ["SchemaOpError", "_coerce_bool", "_strict", "_require_columns", "_apply_rank"],
            "calculate": [
                "SchemaOpError",
                "_UNSAFE_CALCULATE_EXPR", "_ALLOWED_CALCULATE_BINOPS", "_ALLOWED_CALCULATE_UNARYOPS",
                "_validate_calculate_ast", "_parse_calculate_expression", "_expression_has_string_literal",
                "_series_for_concat", "_numeric_operand", "_apply_numeric_binop",
                "_eval_calculate_ast", "_eval_calculate_expression", "_apply_calculate",
            ],
        },
        # Embedded only for a selector of None — the emitter couldn't reduce
        # this node (a schema_version the node rejects, an unparseable
        # pipeline, an op it doesn't know), so the raw config goes to the real
        # execute_schema_editor and it raises, or succeeds, exactly as the
        # live node does. _OP_HANDLERS travels with these, since
        # apply_schema_op is its only reader.
        "fallback_only": [
            "SCHEMA_VERSION", "UnsupportedSchemaVersion", "_step_is_enabled",
            "UI_STEP_TO_OP", "UI_DTYPE_ALIASES", "_map_ui_dtype",
            "_compile_ui_step", "compile_schema_pipeline", "resolve_compiled_ops",
            "_normalize_op", "apply_schema_op", "EXECUTION_ORDER", "_order_ops",
            "execute_schema_editor",
        ],
        "handler_dict_name": "_OP_HANDLERS",
        "handler_fn_prefix": "_apply_",
    },
}

# Hand-written glue that mirrors a real function's control flow when the
# original interleaves NodeItem/Document I/O we deliberately don't reproduce.
# Kept as small and literal a transcription as possible.
_EXTRA_SOURCE: Dict[str, str] = {
    "fuzzy_join": '''
def run_fuzzy_join(primary_df, lookup_df, form_data):
    """
    Mirrors execute_fuzzy_join_dataframe()'s "enriched" output path (the
    default and most common mode), minus parquet I/O and timing. Not
    reproduced: the "match_table" debug output mode, and the
    max_candidate_pairs guard — neither affects the returned dataframe's
    rows/columns in enriched mode.
    """
    primary_df = primary_df.copy()
    lookup_df = lookup_df.copy()

    left_cols, right_cols = _normalize_match_keys(form_data)
    _validate_columns(primary_df, lookup_df, left_cols, right_cols)

    key_join = _pick(form_data, "key_join") or {}
    separator = str(key_join.get("separator", " "))

    prep_config = _resolve_preprocessing_config(form_data)
    datasets_meta = _pick(form_data, "datasets") or {}
    primary_meta = datasets_meta.get("primary") or datasets_meta.get("left") or {}
    lookup_meta = datasets_meta.get("lookup") or datasets_meta.get("right") or {}
    primary_pre_cleaned = bool(primary_meta.get("pre_cleaned"))
    lookup_pre_cleaned = bool(lookup_meta.get("pre_cleaned"))
    lookup_name = str(lookup_meta.get("name") or "lookup").strip() or "lookup"
    lookup_weight = float(lookup_meta.get("weight", 1) or 1)

    cache_norm = {} if form_data.get("cache_normalized_strings", True) else None

    primary_df["_match_str"] = primary_df.apply(lambda r: build_key(r, left_cols, separator), axis=1)
    lookup_df["_match_str"] = lookup_df.apply(lambda r: build_key(r, right_cols, separator), axis=1)

    primary_df["_match_str_norm"] = primary_df["_match_str"].map(
        lambda s: preprocess_string(s, prep_config, pre_cleaned=primary_pre_cleaned, cache=cache_norm)
    )
    lookup_df["_match_str_norm"] = lookup_df["_match_str"].map(
        lambda s: preprocess_string(s, prep_config, pre_cleaned=lookup_pre_cleaned, cache=cache_norm)
    )

    lookup_choices = lookup_df["_match_str_norm"].tolist()
    lookup_positions = list(range(len(lookup_df)))

    blocking_cfg = _pick(form_data, "blocking") or {}
    blocking_enabled = bool(blocking_cfg.get("enabled"))
    block_strategy = str(blocking_cfg.get("strategy", "first_letter"))
    if block_strategy not in _BLOCKING_STRATEGIES:
        block_strategy = "first_letter"
    block_key_norm = "ascii" if blocking_cfg.get("key_normalization") == "ascii" else "lowercase"
    length_bucket_size = int(blocking_cfg.get("length_bucket_size", 3) or 3)

    blocking_index = None
    if blocking_enabled:
        blocking_index = _build_blocking_index(
            lookup_df["_match_str_norm"].tolist(),
            strategy=block_strategy,
            length_bucket_size=length_bucket_size,
            key_normalization=block_key_norm,
        )

    scorer_fn, processor, scorer_method = _get_scorer(form_data)
    threshold = _clamp_threshold(
        _pick(form_data, "matching_threshold", "similarity_threshold", "threshold", default=80)
    )
    max_matches = max(1, int(_pick(form_data, "max_matches_per_row", default=1) or 1))

    output_cfg = _pick(form_data, "output") or {}
    unmatched_handling = str(
        _pick(
            output_cfg, "unmatched_handling", "unmatchedHandling",
            default=_pick(form_data, "unmatched_handling", "unmatchedHandling", default="keep"),
        )
    ).lower()
    if unmatched_handling == "separate_port":
        unmatched_handling = "drop"
    if unmatched_handling not in ("keep", "drop"):
        unmatched_handling = "keep"

    col_cfg = output_cfg.get("columns") or _pick(form_data, "output_columns") or {}
    prefix = str(col_cfg.get("match_column_prefix", "matched_") or "matched_")
    include_score = col_cfg.get("include_match_score", True) is not False
    include_method = col_cfg.get("include_match_method", True) is not False
    include_source = (
        col_cfg.get("include_matched_source_df", col_cfg.get("include_matched_source")) is not False
    )

    output_rows = []
    extract_limit = max_matches

    for p_idx, prow in primary_df.iterrows():
        pstr_norm = prow["_match_str_norm"]

        if blocking_enabled and blocking_index is not None:
            bucket = _blocking_bucket_key(
                pstr_norm, strategy=block_strategy,
                length_bucket_size=length_bucket_size, key_normalization=block_key_norm,
            )
            candidate_positions = blocking_index.get(bucket, [])
        else:
            candidate_positions = lookup_positions

        if not candidate_positions:
            candidates = []
        else:
            sub_choices = [lookup_choices[i] for i in candidate_positions]
            extracted = process.extract(
                pstr_norm, sub_choices, scorer=scorer_fn, limit=extract_limit, processor=processor,
            )
            candidates = []
            for _choice, score, sub_idx in extracted:
                if score < threshold:
                    continue
                global_idx = candidate_positions[sub_idx]
                candidates.append((global_idx, float(score)))

        resolved = _apply_conflict_resolution(candidates, form_data, lookup_weight)

        if resolved:
            for gidx, score in resolved:
                lrow = lookup_df.iloc[gidx]
                row = _enrich_row(
                    prow, lrow, prefix=prefix, include_score=include_score,
                    include_method=include_method, include_source=include_source,
                    scorer_method=scorer_method, lookup_name=lookup_name, score=score,
                )
                output_rows.append(row)
        else:
            if unmatched_handling == "drop":
                continue
            row = _enrich_row(
                prow, None, prefix=prefix, include_score=include_score,
                include_method=include_method, include_source=include_source,
                scorer_method=scorer_method, lookup_name=lookup_name, score=None,
            )
            output_rows.append(row)

    return pd.DataFrame(output_rows)
'''.strip("\n"),
    "aggregation": '''
def run_aggregation(df, form_data):
    """Mirrors aggregate_dataframe() in aggregation.py, minus the parquet load/persist."""
    custom_exprs = _pick(form_data, "custom_expressions", "customExpressions") or []
    df_work = _apply_custom_expressions(df, custom_exprs)
    if _is_pivot_mode(form_data):
        df_out = _run_pivot(df_work, form_data)
    else:
        df_out = _run_groupby_agg(df_work, form_data)
    return _post_process(df_out, form_data)
'''.strip("\n"),
    "rest_api": '''
def run_rest_api(df, form_data):
    """
    Mirrors _build_request_kwargs() + rest_api()'s execute_request branch.

    The request body is the UPSTREAM TABLE as JSON — that is what this node
    exists to do. _upstream_json_records() reads it from the parent's parquet
    through Django; here the frame is already a variable, so the same
    df.to_json(orient='records', date_format='iso') round-trip is done inline
    and handed to the real _format_upstream_json_body(), which applies
    upstream_body_format: a single row becomes one object, several become
    {"records": [...]}, and 'array' forces a plain list.

    The live node reports a >=400 response by setting pipeline_status 'error',
    which stops a workflow run. A script has no pipeline, so the equivalent is
    raising — with the status and parsed body, which response.raise_for_status()
    would have thrown away.

    Returns (response dataframe, response metadata).
    """
    method = _normalize_method(form_data.get('method'))
    url = _validate_url(form_data.get('url'))

    headers = _pairs_to_dict(_coerce_list(form_data.get('headers')))
    params = _pairs_to_dict(_first_form_value(form_data, 'queryParams', 'query_params'))
    _apply_auth(form_data, headers, params)

    kwargs = {
        'headers': headers,
        'params': params or None,
        'timeout': REQUEST_TIMEOUT_MS / 1000,
        'allow_redirects': True,
    }

    if method in METHODS_WITH_BODY:
        _set_header_if_absent(headers, 'Content-Type', 'application/json')
        if df is None or df.empty:
            raise ValueError(
                'Upstream table is empty. Connect an upstream node and run it before sending.'
            )
        records = json.loads(df.to_json(orient='records', date_format='iso'))
        kwargs['json'] = _format_upstream_json_body(records, form_data)
        kwargs['headers'] = headers

    start = time.perf_counter()
    response = requests.request(method, url, **kwargs)
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    data = _parse_response_body(response)

    status = response.status_code
    if status == 0 or status >= 400:
        raise ValueError(f'Rest API request failed ({status} {response.reason}): {data}')

    meta = {
        'status': status,
        'statusText': response.reason,
        'time_ms': elapsed_ms,
        'rows_sent': 0 if df is None else len(df),
    }
    return _response_body_to_dataframe(data), meta
'''.strip("\n"),
    "predict": '''
def _predict_threshold(form_data):
    """
    Mirrors _resolve_classification_threshold() in predict.py, which takes a
    NodeItem but never reads it — only form_data, defaulting to 0.5.
    """
    explicit = _pick(
        form_data,
        "classification_threshold",
        "classificationThreshold",
        "decision_threshold",
        "decisionThreshold",
        "threshold",
    )
    if explicit is not None:
        return float(explicit)
    return 0.5


def run_predict(raw_df, booster, form_data, train_config, preprocessor=None):
    """
    Mirrors _prepare_inference_dataframe() + execute_predict() in predict.py,
    minus the parquet persistence.

    The node works out which nodes hold the model, the inference rows and the
    fitted preprocessor by walking the graph; all three are variables here and
    are passed in.

    Whether the rows need preprocessing stays a RUNTIME decision, exactly as in
    the node: if the frame already carries the model's feature columns it is
    scored as-is, otherwise it is transformed with the saved artifact (transform
    only, never refit). The preprocessor is also what decodes class labels, so
    it is used even when no transform was needed.

    predict_config drops model_file_id / model_node_item_id — database ids.

    Returns (scored dataframe, predict_config, stats).
    """
    task_type = _normalize_task_type((train_config or {}).get("task_type"))
    if not task_type:
        raise ValueError('train_config.task_type must be "classification" or "regression".')

    feature_names = [str(c) for c in ((train_config or {}).get("feature_names") or [])]
    if not feature_names:
        raise ValueError("train_config.feature_names is required. Run Train on preprocessed data first.")

    missing_in_raw = [c for c in feature_names if c not in raw_df.columns]
    if not missing_in_raw:
        prepared_df = raw_df
    else:
        if preprocessor is None:
            raise ValueError(f"Model feature columns missing in input data: {missing_in_raw}")
        prepared_df = _transform_inference_with_preprocessor(raw_df, preprocessor)

    missing = [c for c in feature_names if c not in prepared_df.columns]
    if missing:
        raise ValueError(f"Model feature columns missing in input data: {missing}")
    X = prepared_df[feature_names].copy()

    classification_threshold = 0.5
    if task_type == "classification":
        classification_threshold = _predict_threshold(form_data)

    prediction, proba = _predict_inference(
        booster,
        X,
        task_type,
        classification_threshold=classification_threshold,
    )

    target_column = (train_config or {}).get("target_column")
    decoded_prediction = _decode_class_predictions(
        prediction,
        task_type=task_type,
        preprocessor_artifact=preprocessor,
    )
    scored_df = _append_prediction_columns(
        raw_df,
        prediction,
        proba,
        decoded_prediction=decoded_prediction,
        target_column=target_column,
    )
    stats = _prediction_stats(
        prediction,
        task_type,
        decoded_prediction=decoded_prediction,
    )

    label_classes = _label_classes_from_artifact(preprocessor)
    predict_config = {
        "task_type": task_type,
        "target_column": target_column,
        "prediction_column": _prediction_output_column(target_column),
        "feature_names": list(X.columns),
        "n_rows_scored": len(scored_df),
        "status": "complete",
        "library": "lightgbm",
        "sklearn_version": sklearn.__version__,
    }
    if label_classes:
        predict_config["label_classes"] = label_classes
    if task_type == "classification":
        predict_config["classification_threshold"] = _json_safe(classification_threshold)

    return scored_df, predict_config, stats
'''.strip("\n"),
    "evaluation": '''
def _evaluation_threshold(form_data):
    """
    Mirrors _resolve_classification_threshold() in predict.py, which evaluation
    imports. The original takes a NodeItem but never reads it — it only looks at
    form_data and falls back to 0.5.
    """
    explicit = _pick(
        form_data,
        "classification_threshold",
        "classificationThreshold",
        "decision_threshold",
        "decisionThreshold",
        "threshold",
    )
    if explicit is not None:
        return float(explicit)
    return 0.5


def run_evaluation(raw_test_df, booster, form_data, train_config, preprocessor):
    """
    Mirrors _prepare_test_dataframe() + execute_evaluation() in evaluation.py,
    minus the Plotly figures.

    The node locates its three inputs through Django — the booster from a
    Document, the fitted preprocessor via an ancestor Preprocess node's
    Document, and the raw holdout from an ancestor Split Data node's test
    parquet. All three are already variables here, so they are passed in.

    The leakage contract is preserved exactly: only the artifact's
    feature_columns reach pipeline.transform / feature_selector.transform, the
    target is encoded separately afterwards, and the model scores on
    train_config.feature_names only.

    eval_config drops model_file_id / train_node_id / preprocessor_file_id /
    test_parquet_file_id / split_node_item_id — every one is a database
    identifier with no meaning in a standalone script.

    Returns (metrics, eval_config).
    """
    average = _normalize_average(_pick(form_data, "average", default="weighted"))
    classification_threshold = _evaluation_threshold(form_data)

    test_df = _transform_test_with_preprocessor(raw_test_df, preprocessor)
    prep_meta = {
        "output_feature_names": [
            str(c) for c in (preprocessor.get("output_feature_names") or [])
        ],
        "label_classes": _label_classes_from_artifact(preprocessor),
    }

    task_type = _task_type_from_train_config(train_config)
    target = _target_from_train_config(train_config)
    feature_cols, feature_warnings = _feature_names_from_train_config(
        train_config,
        target,
        prep_meta.get("output_feature_names"),
    )
    X, y_true = _prepare_xy(test_df, target, feature_cols, task_type)
    n_samples = len(X)
    n_model_classes = booster_num_classes(booster)

    if task_type == "regression":
        y_pred, y_proba = booster.predict(X), None
    else:
        y_pred, y_proba = classification_predict(
            booster, X, classification_threshold=classification_threshold,
        )
        if y_proba is not None:
            y_proba = normalize_classification_proba(y_proba, n_samples, n_model_classes)

    eval_warnings = list(feature_warnings)
    curve_warnings = []
    skipped_figures = []

    if task_type == "classification":
        class_labels, display_labels = _resolve_evaluation_class_labels(booster, prep_meta)
        n_classes = len(class_labels)
        curve_warnings, skipped_figures = _classification_curve_metadata(n_classes, y_proba)
        y_score = (
            binary_positive_scores(y_proba, n_samples)
            if n_classes == 2 and y_proba is not None
            else None
        )
        metrics = _classification_metrics(
            y_true, y_pred, average,
            class_labels=class_labels,
            display_labels=display_labels,
            y_score=y_score,
            y_proba=y_proba if n_classes > 2 else None,
        )
    else:
        metrics = _regression_metrics(y_true, y_pred)

    eval_config = {
        "task_type": train_config.get("task_type"),
        "target_column": train_config.get("target_column"),
        "status": "complete",
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
        "model_library": train_config.get("library", "lightgbm"),
        "feature_names": feature_cols,
        "n_samples": n_samples,
        "average": average,
    }
    if task_type == "classification":
        eval_config["classification_threshold"] = classification_threshold
        eval_warnings.extend(curve_warnings)
        eval_config["n_classes"] = n_classes
        eval_config["roc_pr_charts_available"] = y_score is not None
        if skipped_figures:
            eval_config["skipped_plotly_figures"] = skipped_figures
    if eval_warnings:
        eval_config["warnings"] = eval_warnings
    return metrics, eval_config
'''.strip("\n"),
    "feature_rank": '''
def run_feature_rank(booster, form_data, train_config=None):
    """
    Mirrors execute_feature_rank() in feature_rank.py.

    Takes the booster directly instead of a model_ctx: the live node resolves
    model_ctx by walking NodeItems/Connections and then loads the booster from
    a Wagtail Document, whereas here the Train step's estimator is in scope and
    `model.booster_` is that same object. rank_config drops model_file_id and
    model_node_item_id for the same reason — they are database identifiers.

    Returns (ranked scores, rank_config).
    """
    top_n = _int_param(form_data, "top_n", "topN", "max_features", "maxFeatures", default=25)
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    precision = _int_param(form_data, "precision", default=3)
    if precision < 0:
        raise ValueError("precision must be >= 0.")

    train_config = train_config or {}
    feature_names = _resolve_feature_names(booster, train_config)
    importance_type = _resolve_importance_type(
        _pick(form_data, "importance_type", "importanceType"),
    )

    try:
        importances = np.asarray(
            booster.feature_importance(importance_type=importance_type),
            dtype=float,
        )
    except Exception as e:
        raise ValueError(f"Could not read feature importance ({importance_type}).") from e

    ignore_zero = _resolve_ignore_zero(form_data)
    ranked = _ranked_importance(
        feature_names,
        importances,
        top_n=top_n,
        ignore_zero=ignore_zero,
        precision=precision,
    )

    rank_config = {
        "importance_type": importance_type,
        "importance_description": _IMPORTANCE_LABELS.get(importance_type, importance_type),
        "top_n": top_n,
        "ignore_zero": ignore_zero,
        "precision": precision,
        "n_features": len(feature_names),
        "n_features_shown": len(ranked),
        "status": "complete",
        "library": "lightgbm",
        "lightgbm_version": lgb.__version__,
    }
    return ranked, rank_config
'''.strip("\n"),
    "train": '''
def _train_resolve_target_column(form_data, ml_config):
    """
    Mirrors _resolve_target_column() in train.py. The original falls back to
    walking parents for an ml_config target; the export is handed the ml_config
    directly instead.
    """
    target = _pick(form_data, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    target = (ml_config or {}).get("target_column")
    if target:
        return str(target)
    raise ValueError("target_column is required.")


def _train_resolve_feature_columns(df, ml_config, target):
    """Mirrors _resolve_feature_columns() in train.py (see note above)."""
    selected = (ml_config or {}).get("selected_features")
    if selected:
        return [str(c) for c in selected if str(c) in df.columns and str(c) != target]

    return [
        c
        for c in df.columns
        if c != target and pd.api.types.is_numeric_dtype(df[c])
    ]


def run_train(train_df, form_data, ml_config=None, valid_df=None):
    """
    Mirrors execute_train() in train.py, minus the parquet/model persistence and
    the training-curve figure.

    The fitted model is returned as a plain object rather than written out as a
    LightGBM .txt Wagtail Document — handing it to the downstream predict /
    evaluate / feature-rank steps is what that round-trip existed for, and in a
    single script it is just a variable.

    `valid_df` is only ever used for early stopping, never for fitting, exactly
    as in the node. train_config omits preprocessor_file_id: it records which
    Document held the fitted preprocessor, which has no meaning here (the
    preprocess step's artifact is a variable in this script).

    Returns (fitted model, train_config, training_metrics).
    """
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    if not task_type:
        raise ValueError('task_type must be "classification" or "regression".')

    target = _train_resolve_target_column(form_data, ml_config)
    feature_cols = _train_resolve_feature_columns(train_df, ml_config, target)
    X_train, y_train = _prepare_xy(train_df, target, feature_cols, task_type)
    params = _hyperparameters(form_data, task_type)
    model = _build_model(task_type, params)

    use_early_stopping = _truthy(_pick(form_data, "use_early_stopping", "useEarlyStopping"))
    early_stopping_rounds = _int_param(
        form_data,
        "early_stopping_rounds",
        "earlyStoppingRounds",
        default=_DEFAULT_HYPERPARAMS["early_stopping_rounds"],
    )

    eval_set = [(X_train, y_train)]
    eval_names = ["train"]
    callbacks = []

    if use_early_stopping and valid_df is not None:
        X_valid, y_valid = _prepare_xy(valid_df, target, feature_cols, task_type)
        eval_set.append((X_valid, y_valid))
        eval_names.append("valid")
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

    fit_kwargs = {
        "eval_set": eval_set,
        "eval_names": eval_names,
    }
    if callbacks:
        fit_kwargs["callbacks"] = callbacks

    model.fit(X_train, y_train, **fit_kwargs)

    training_metrics = _eval_history_summary(model)

    train_config = {
        "task_type": task_type,
        "target_column": target,
        "feature_names": feature_cols,
        "hyperparameters": params,
        "use_early_stopping": use_early_stopping and valid_df is not None,
        "early_stopping_rounds": early_stopping_rounds if use_early_stopping else None,
        "status": "complete",
        "library": "lightgbm",
        "lightgbm_version": lgb.__version__,
    }
    return model, train_config, training_metrics
'''.strip("\n"),
    "preprocess": '''
def run_fit_preprocess(df, form_data, ml_config):
    """
    Mirrors execute_fit_preprocess() in preprocess.py, minus the parquet and
    joblib persistence.

    The original starts by walking parent NodeItems for an upstream ml_config;
    here it is passed in, because the exported script already has it — the
    Feature Selection step computed it a few lines earlier and it depends on
    the data, so threading the live value keeps this step honest rather than
    freezing a copy taken when the node last ran.

    Returns (transformed dataframe, artifact). The artifact holds the fitted
    pipeline / selector / target encoder that the Wagtail Document round-trip
    existed to hand to the downstream train and predict steps.
    """
    target = _resolve_target_column(ml_config)
    if target not in df.columns:
        raise ValueError(f"target_column '{target}' not found in data.")

    task_type = _resolve_task_type(ml_config)
    feature_cols = _resolve_feature_columns(df, ml_config, target)
    numeric_cols, categorical_cols = _split_column_types(df, feature_cols)

    pipeline = _build_fitting_pipeline(numeric_cols, categorical_cols, form_data)
    passthrough = _passthrough_columns(ml_config)
    # Keep the passthrough columns through the row filtering so
    # _assemble_output_frame can put them back — same as execute_fit_preprocess.
    carried = [
        col for col in passthrough
        if col in df.columns and col != target and col not in feature_cols
    ]
    work = df[[target, *feature_cols, *carried]].dropna(subset=[target]).copy()
    if work.empty:
        raise ValueError("No rows remain after dropping null targets.")

    X = work[feature_cols]
    pipeline.fit(X)

    output_names = _output_feature_names(pipeline)
    transformed = pipeline.transform(X)
    transformed, output_names, feature_selector, feature_selection_meta = _apply_feature_selection(
        transformed,
        output_names,
        work[target],
        task_type,
        form_data,
    )

    target_encoder, target_values = _encode_target(work, target, task_type, form_data)
    out_df = _assemble_output_frame(
        transformed,
        output_names,
        work,
        target,
        target_values,
        passthrough,
    )

    column_mapping = _build_column_mapping(output_names, numeric_cols, categorical_cols, form_data)
    preprocess_config = _preprocess_config_from_form(form_data, ml_config, status="complete")
    preprocess_config.update({
        "target_column": target,
        "task_type": task_type,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "categorical_encoders": _categorical_encoders_map(form_data, categorical_cols),
        "output_feature_names": output_names,
        "n_output_features": len(output_names),
        "n_rows": len(out_df),
    })
    if feature_selection_meta:
        preprocess_config["feature_selection"] = feature_selection_meta

    artifact = {
        "pipeline": pipeline,
        "feature_selector": feature_selector,
        "target_encoder": target_encoder,
        "target_column": target,
        "feature_columns": feature_cols,
        "passthrough_columns": passthrough,
        "output_feature_names": output_names,
        "column_mapping": column_mapping,
        "config": preprocess_config,
        "ml_config": _build_ml_config(
            ml_config,
            target=target,
            task_type=task_type,
            output_feature_names=output_names,
        ),
    }
    return out_df, artifact
'''.strip("\n"),
    "feature_select": '''
def _schema_resolve_target_column(form_data, upstream_target=None):
    """
    Mirrors _resolve_target_column() in feature_select.py. The original falls
    back to walking parents for an ml_config target; that walk needs live
    NodeItem rows, so the export resolves it at save time and passes it in.
    """
    target = _pick(form_data, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    if upstream_target:
        return str(upstream_target)
    raise ValueError("target_column is required.")


def _schema_resolve_task_type(form_data, y, upstream_task_type=None):
    """Mirrors _resolve_task_type_for_schema() in feature_select.py."""
    task_raw = _pick(form_data, "task_type", "taskType") or upstream_task_type or "auto"
    if _normalize_task_type(task_raw) == "auto":
        return _detect_task_type(y)
    return _normalize_task_type(task_raw, default="classification")


def run_feature_schema(df, form_data, upstream_target=None, upstream_task_type=None):
    """
    Mirrors execute_feature_schema() in feature_select.py.

    This node validates the modeling schema and returns ml_config; it does not
    touch a single cell, so the dataframe passes straight through. The
    validation and the two data-dependent fields are the point of running it:
    task_type "auto" is inferred from the target column's own values, and
    selected_features, when no explicit list was picked, is every column except
    the target, passthrough and ignored ones. Downstream Preprocess / Train
    read exactly these two.
    """
    target = _schema_resolve_target_column(form_data, upstream_target)
    passthrough = _passthrough_columns(form_data)
    ignored = _ignored_columns(form_data)

    raw_explicit = _pick(form_data, "feature_columns", "featureColumns")
    if raw_explicit is not None and not isinstance(raw_explicit, list):
        raise ValueError("feature_columns must be a list of column names.")
    explicit = _explicit_feature_columns(form_data)

    feature_cols = _schema_feature_columns(df, target, passthrough, ignored, explicit)
    if not feature_cols:
        raise ValueError(
            "No feature columns in schema. Set feature_columns or ensure columns exist "
            "besides target, passthrough, and ignored."
        )

    _validate_schema_columns(
        df,
        target=target,
        passthrough=passthrough,
        ignored=ignored,
        feature_cols=feature_cols,
    )

    y = _normalize_target_series(df[target])
    task_type = _schema_resolve_task_type(form_data, y.dropna(), upstream_task_type)

    candidates = _schema_feature_columns(df, target, passthrough, ignored, None)
    return {
        "target_column": target,
        "task_type": task_type,
        "id_column": _id_column(form_data),
        "passthrough_columns": passthrough,
        "ignored_columns": ignored,
        "exclude_columns": ignored,
        "feature_columns": list(explicit) if explicit else feature_cols,
        "candidate_features": candidates,
        "selected_features": feature_cols,
        "n_candidates": len(candidates),
        "n_selected": len(feature_cols),
        "status": "complete",
    }
'''.strip("\n"),
    "clustering": '''
def _resolve_feature_columns(df, form_data, upstream_features=None):
    """
    Mirrors _resolve_feature_columns() in clustering.py. The original derives
    `upstream` by walking this node's parents for an ml_config with
    selected_features (a Preprocess/Feature-select node upstream); that walk
    needs live NodeItem rows, so the export resolves it once at save time and
    passes the resulting column list in as upstream_features.
    """
    passthrough = _passthrough_columns(form_data)
    ignored = _ignored_columns(form_data)

    explicit_raw = _pick(form_data, "feature_columns", "featureColumns")
    explicit = None
    if explicit_raw is not None:
        if not isinstance(explicit_raw, list):
            raise ValueError("feature_columns must be a list of column names.")
        explicit = explicit_raw

    feature_cols = _numeric_feature_columns(
        df,
        explicit=explicit,
        passthrough=passthrough,
        ignored=ignored,
        upstream_features=upstream_features,
    )
    if not feature_cols:
        raise ValueError(
            "No numeric feature columns found. Set feature_columns or connect Preprocess upstream."
        )
    return feature_cols, passthrough, ignored


def run_clustering(df, form_data, upstream_features=None):
    """
    Mirrors execute_clustering() in clustering.py, minus parquet I/O and the
    PCA preview figure (the live node renders that for the editor canvas; the
    labelled dataframe is what the pipeline actually carries forward — add a
    Scatter Plot node downstream if you want the picture).

    Returns (labelled dataframe, cluster_config, cluster_metrics).
    """
    if df.empty:
        raise ValueError("Cannot cluster an empty dataset.")

    algorithm = _normalize_algorithm(_pick(form_data, "algorithm", default="kmeans"))
    cluster_label_column = _cluster_label_name(form_data)
    if cluster_label_column in df.columns:
        raise ValueError(
            f'Output column "{cluster_label_column}" already exists. '
            "Choose a different cluster_label_column."
        )

    feature_cols, passthrough, ignored = _resolve_feature_columns(
        df, form_data, upstream_features
    )
    if len(df) < 2:
        raise ValueError("Need at least 2 rows for clustering.")

    scale_features = _truthy(_pick(form_data, "scale_features", "scaleFeatures", default=True))
    X, scaler = _scale_matrix(_feature_matrix(df, feature_cols), scale=scale_features)

    clusterer = _build_clusterer(form_data, algorithm)
    labels = np.asarray(clusterer.fit_predict(X), dtype=int)

    cluster_metrics = _compute_cluster_metrics(
        X,
        labels,
        algorithm=algorithm,
        inertia=getattr(clusterer, "inertia_", None),
    )
    cluster_centers = _extract_cluster_centers(clusterer, feature_cols, scaler)
    if cluster_centers is not None:
        cluster_metrics["cluster_centers"] = cluster_centers

    out_df = df.copy()
    out_df[cluster_label_column] = labels

    cluster_config = _cluster_config_from_form(
        form_data,
        algorithm=algorithm,
        feature_columns=feature_cols,
        cluster_label_column=cluster_label_column,
        scale_features=scale_features,
        status="complete",
    )
    cluster_config["passthrough_columns"] = passthrough
    cluster_config["ignored_columns"] = ignored

    return out_df, cluster_config, cluster_metrics
'''.strip("\n"),
    "split_data": '''
def run_split_data(df, form_data):
    """
    Mirrors execute_split_data() in split_data.py, minus parquet I/O and the
    upstream-node ml_config lookup for auto-stratify (this node's own
    stratify_column / target_column is honored; an ancestor node's target
    is not — that traversal needs live NodeItem parents this export doesn't have).
    """
    if df.empty:
        raise ValueError("Cannot split an empty dataset.")

    test_size_raw = _pick(form_data, "test_size", "testSize", default=0.25)
    train_size_raw = _pick(form_data, "train_size", "trainSize")
    random_state = _pick(form_data, "random_state", "randomState", default=42)
    shuffle = _truthy(_pick(form_data, "shuffle", default=True))

    split_kwargs = {
        "random_state": int(random_state) if random_state is not None else None,
        "shuffle": shuffle,
    }

    train_size_val = _normalize_train_size(train_size_raw)
    if train_size_val is not None:
        split_kwargs["train_size"] = train_size_val
    else:
        split_kwargs["test_size"] = _normalize_test_size(test_size_raw)

    mode = str(_pick(form_data, "stratify_mode", "stratifyMode", default="auto")).strip().lower()
    stratify_col = _pick(
        form_data, "stratify_column", "stratifyColumn", "target_column", "targetColumn"
    )
    if mode != "none" and stratify_col and stratify_col in df.columns and shuffle:
        series = df[stratify_col]
        ok, _reason = _stratify_class_check(series)
        if ok:
            task_type = _detect_task_type(series)
            if mode == "column" or task_type == "classification":
                if pd.api.types.is_numeric_dtype(series):
                    split_kwargs["stratify"] = series.to_numpy()
                else:
                    split_kwargs["stratify"], _ = pd.factorize(series.astype(str))

    train_df, test_df = train_test_split(df, **split_kwargs)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise ValueError(
            "Split produced an empty train or test set. Adjust test_size / train_size."
        )
    return train_df, test_df
'''.strip("\n"),
    "text_loader": '''
def load_text_document(filepath, form_data):
    """
    Mirrors text_loader()'s pure path: resolve the format from the file
    extension, extract the text, split it into segments, and build the table.

    Not reproduced: the Wagtail Document lookup (this reads a file next to the
    script instead) and the parquet artifact the live node writes for the next
    node — here the frame is simply handed on in-process. The `source` column
    therefore holds the file's name rather than its Documents title.
    """
    extension = os.path.splitext(str(filepath))[1].lower()
    file_type = SUPPORTED_EXTENSIONS.get(extension)
    if file_type is None:
        raise TextLoaderError(
            f'"{filepath}" is a {extension or "no-extension"} file. '
            f"This node reads {', '.join(sorted(SUPPORTED_EXTENSIONS))} files."
        )

    with open(filepath, "rb") as handle:
        pages = EXTRACTORS[file_type](handle)

    if not any(text.strip() for _, text in pages):
        detail = (
            " If it is a scanned document, its pages are images and need OCR first."
            if file_type == "pdf" else ""
        )
        raise TextLoaderError(f'No text could be read from "{filepath}".{detail}')

    source = os.path.basename(str(filepath))
    df = build_dataframe(split_pages(pages, form_data), source, form_data)
    if df.empty:
        raise TextLoaderError(
            f'"{filepath}" produced no text segments with the current split settings.'
        )
    return df
'''.strip("\n"),
}


def _get_toplevel_source(module, name: str) -> str:
    """Exact source text of one top-level def/class/assignment, by name."""
    source = inspect.getsource(module)
    tree = ast.parse(source)
    for node in tree.body:
        names: List[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        if name in names:
            segment = ast.get_source_segment(source, node)
            if segment is not None:
                return segment.rstrip("\n")
    raise ValueError(f"{name!r} not found at module top level of {module.__name__}")


def _toplevel_name(source: str) -> str:
    """The single top-level name a rendered source part defines."""
    node = ast.parse(source).body[0]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign):
        return node.target.id
    raise ValueError(f"Cannot determine the name defined by: {source[:60]!r}")


def _modular_helper_parts(
    ntype: str, selector: Optional[FrozenSet[str]]
) -> List[Tuple[str, str]]:
    spec = _MODULAR_SPECS[ntype]
    mod = importlib.import_module(spec["module"])
    # A name may live in a module other than the spec's own — evaluation's
    # prediction-shape helpers are lgb_inference's, shared with predict.
    # Keyed by name because within one block a name is unique either way.
    other_modules = {
        name: importlib.import_module(path)
        for path, names in (spec.get("extra_modules") or {}).items()
        for name in names
    }
    all_steps: List[str] = list(spec["steps"].keys())
    active_steps = all_steps if selector is None else [s for s in all_steps if s in selector]

    names: List[str] = list(spec["core"])
    if selector is None:
        for n in spec.get("fallback_only", ()):
            if n not in names:
                names.append(n)
    for step in active_steps:
        for n in spec["steps"][step]:
            if n not in names:
                names.append(n)

    parts = [(n, _get_toplevel_source(other_modules.get(n, mod), n)) for n in names]

    # The hand-written entry point in _EXTRA_SOURCE. "core" means every
    # narrowing needs it (preprocess always calls run_fit_preprocess);
    # otherwise only a selector of None does — aggregation writes its groupby
    # out and reaches run_aggregation solely for a config the node rejects.
    extra = _EXTRA_SOURCE.get(ntype)
    if extra and (selector is None or spec.get("extra_source") == "core"):
        parts.append((_toplevel_name(extra), extra))

    handler_dict_name = spec.get("handler_dict_name")
    if handler_dict_name and active_steps and selector is None:
        prefix = spec["handler_fn_prefix"]
        entries = ", ".join(f'"{s}": {prefix}{s}' for s in active_steps)
        parts.append((handler_dict_name, f"{handler_dict_name} = {{{entries}}}"))

    return parts


def _helper_parts(
    ntype: str, selector: Optional[FrozenSet[str]] = None
) -> List[Tuple[str, str]]:
    """(defined name, exact source) for each top-level item of one block."""
    if ntype in _MODULAR_SPECS:
        return _modular_helper_parts(ntype, selector)
    items = _SOURCE_ITEMS.get(ntype)
    if not items:
        return []
    parts = [
        (name, _get_toplevel_source(importlib.import_module(mod_path), name))
        for mod_path, name in items
    ]
    extra = _EXTRA_SOURCE.get(ntype)
    if extra:
        parts.append((_toplevel_name(extra), extra))
    return parts


def _tokenwise_rename(source: str, renames: Mapping[str, str]) -> str:
    """
    Rename identifiers in `source`, rewriting NAME tokens only.

    Deliberately not a regex over the text: a bare `\\b_pick\\b` would also
    hit the word inside a docstring, a comment, or an error-message f-string,
    and those are part of the verbatim source we're contracted to preserve.
    Tokenizing also skips attribute access (`obj._pick`), which belongs to
    the object, not to us. Everything not renamed stays byte-identical —
    each edit is spliced back in at the token's own line/column.
    """
    if not renames:
        return source
    lines = source.splitlines(keepends=True)
    edits: List[Tuple[int, int, int, str]] = []
    after_dot = False
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.NAME:
            if not after_dot and tok.string in renames:
                edits.append((tok.start[0], tok.start[1], tok.end[1], renames[tok.string]))
            after_dot = False
        elif tok.type == tokenize.OP:
            after_dot = tok.string == "."
        elif tok.type not in (
            tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
            tokenize.INDENT, tokenize.DEDENT,
        ):
            after_dot = False
    for row, col_start, col_end, new in reversed(edits):
        line = lines[row - 1]
        lines[row - 1] = line[:col_start] + new + line[col_end:]
    return "".join(lines)


def _resolve_collisions(
    parts_by_type: Dict[str, List[Tuple[str, str]]]
) -> Dict[str, List[Tuple[str, str]]]:
    """
    Make blocks that share a module-level name safe to concatenate.

    The real modules each own their namespace, so several of them define a
    private helper of the same name — `_pick`, `_truthy`, `_coerce_bool`,
    `_normalize_op`, `_try_parse_number`, `_OPERATOR_ALIASES`,
    `_SUPPORTED_OPS`. Pasted into one script they land in one namespace and
    the last definition wins, silently rebinding it for the earlier block
    too. aggregation's `_normalize_op(raw: str)` vs schema_editor's
    `_normalize_op(op: dict)` crashes outright; filter vs condition_router
    quietly swaps the operator table and returns wrong rows.

    Two outcomes:
      - Same source in every block (`_pick`): keep the first, drop the rest.
        One definition is what a hand-written script would have anyway.
      - Differing source: qualify each with its own type, so
        `_normalize_op` becomes `_aggregation_normalize_op` /
        `_schema_editor_normalize_op` and each block calls its own.
    """
    owners: Dict[str, List[str]] = {}
    sources: Dict[str, Dict[str, str]] = {}
    for ntype, parts in parts_by_type.items():
        for name, src in parts:
            owners.setdefault(name, []).append(ntype)
            sources.setdefault(name, {})[ntype] = src

    drops: Dict[str, Set[str]] = {t: set() for t in parts_by_type}
    renames: Dict[str, Dict[str, str]] = {t: {} for t in parts_by_type}
    for name, types in owners.items():
        if len(types) < 2:
            continue
        if len(set(sources[name].values())) == 1:
            for t in types[1:]:
                drops[t].add(name)
            continue
        if name in _ENTRY_POINTS:
            # Renaming would strand the call site emitters.py writes. No
            # current pair collides here; fail loudly rather than ship a
            # script whose entry point resolves to another node's helper.
            raise ValueError(
                f"Entry point {name!r} is defined differently by "
                f"{sorted(types)}; it cannot be disambiguated by renaming."
            )
        for t in types:
            renames[t][name] = f"_{t}_{name.lstrip('_')}"

    resolved: Dict[str, List[Tuple[str, str]]] = {}
    for ntype, parts in parts_by_type.items():
        kept = [(n, s) for n, s in parts if n not in drops[ntype]]
        rename_map = renames[ntype]
        resolved[ntype] = [
            (rename_map.get(n, n), _tokenwise_rename(s, rename_map)) for n, s in kept
        ]
    return resolved


def helper_block(ntype: str, selector: Optional[FrozenSet[str]] = None) -> str:
    """
    Render the embedded source block for one node type (empty if none
    registered). For a modular type (aggregation, filter, cleaning,
    schema_editor),
    ``selector`` restricts embedding to that set of step/op names — None means "every
    step this type supports" (used when a node's config couldn't be safely
    narrowed, e.g. an unparseable pipeline — fall back to the full block).

    Renders this type in isolation, so it does no cross-block collision
    handling; go through helper_blocks_for_types when emitting more than one.
    """
    return "\n\n\n".join(src for _, src in _helper_parts(ntype, selector))


def helper_blocks_for_types(
    type_selectors: Mapping[str, Optional[FrozenSet[str]]]
) -> Dict[str, str]:
    """
    One rendered block per distinct node type with a registry entry, already
    de-collided against each other (see _resolve_collisions).

    ``type_selectors`` maps each type to its selector (see helper_block) —
    for a modular type, generate.py has already unioned every plan step's
    active-step set across every node of that type, so the shared block
    covers everything any of them actually calls, and nothing they don't.
    Iteration order is the plan's first-appearance order, which decides
    which block keeps a shared definition and which defer to it.
    """
    parts_by_type = {
        t: _helper_parts(t, selector)
        for t, selector in type_selectors.items()
        if t in _SOURCE_ITEMS or t in _MODULAR_SPECS
    }
    return {
        t: "\n\n\n".join(src for _, src in parts)
        for t, parts in _resolve_collisions(parts_by_type).items()
    }
