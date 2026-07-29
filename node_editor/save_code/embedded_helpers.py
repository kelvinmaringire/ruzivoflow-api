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
    "apply_filter_pipeline", "parse_filter_conditions", "run_aggregation",
    "merge_pair", "run_fuzzy_join", "evaluate_condition", "resolve_column_value",
    "run_split_data", "_run_pipeline", "execute_schema_editor",
    "resolve_compiled_ops",
})

# node type -> ordered (module_path, name) pairs to embed, in dependency order.
_SOURCE_ITEMS: Dict[str, List[Tuple[str, str]]] = {
    "filter": [
        ("node_editor.utils.data.filter", "_OPERATOR_ALIASES"),
        ("node_editor.utils.data.filter", "_SUPPORTED_OPS"),
        ("node_editor.utils.data.filter", "_COMPARISON_OPS_REQUIRING_VALUE"),
        ("node_editor.utils.data.filter", "normalize_filter_operator"),
        ("node_editor.utils.data.filter", "_series_as_string"),
        ("node_editor.utils.data.filter", "_try_parse_number"),
        ("node_editor.utils.data.filter", "_try_parse_datetime"),
        ("node_editor.utils.data.filter", "_numeric_equals_mask"),
        ("node_editor.utils.data.filter", "_compare_values_for_equals"),
        ("node_editor.utils.data.filter", "_apply_ordered_compare"),
        ("node_editor.utils.data.filter", "_mask_numeric_compare"),
        ("node_editor.utils.data.filter", "build_filter_mask"),
        ("node_editor.utils.data.filter", "parse_filter_conditions"),
        ("node_editor.utils.data.filter", "apply_filter_pipeline"),
    ],
    "aggregation": [
        ("node_editor.utils.data.aggregation", "_TIME_FREQ"),
        ("node_editor.utils.data.aggregation", "_OP_CANON"),
        ("node_editor.utils.data.aggregation", "_pick"),
        ("node_editor.utils.data.aggregation", "_truthy"),
        ("node_editor.utils.data.aggregation", "_is_pivot_mode"),
        ("node_editor.utils.data.aggregation", "_normalize_op"),
        ("node_editor.utils.data.aggregation", "_eval_custom_expression"),
        ("node_editor.utils.data.aggregation", "_apply_custom_expressions"),
        ("node_editor.utils.data.aggregation", "_flatten_columns"),
        ("node_editor.utils.data.aggregation", "_run_pivot"),
        ("node_editor.utils.data.aggregation", "_dtype_label"),
        ("node_editor.utils.data.aggregation", "_validate_time_bucket_column"),
        ("node_editor.utils.data.aggregation", "_build_named_aggs"),
        ("node_editor.utils.data.aggregation", "_run_groupby_agg"),
        ("node_editor.utils.data.aggregation", "_post_process"),
    ],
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
    # train.py's fit path. Its NodeItem-bound functions —
    # _find_upstream_ml_config, _resolve_target_column, _resolve_feature_columns
    # and execute_train — are re-expressed in _EXTRA_SOURCE against a plain
    # target name / feature list resolved at export time. The training-curve
    # figure is left out for the same reason clustering's PCA scatter is: it's
    # editor-canvas chrome, and the fitted model is what the pipeline carries.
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
    "split_data": [
        ("node_editor.utils.machine_learning.split_data", "_pick"),
        ("node_editor.utils.machine_learning.split_data", "_truthy"),
        ("node_editor.utils.machine_learning.split_data", "_parse_fraction_or_percent"),
        ("node_editor.utils.machine_learning.split_data", "_normalize_test_size"),
        ("node_editor.utils.machine_learning.split_data", "_normalize_train_size"),
        ("node_editor.utils.machine_learning.split_data", "_detect_task_type"),
        ("node_editor.utils.machine_learning.split_data", "_stratify_class_check"),
    ],
}

# node type -> modular spec, for dispatcher-style nodes (cleaning/schema_editor)
# whose real implementation is a fixed entry point plus a handful of
# independent per-step handlers. A single cleaning node using only
# "duplicates" has no business dragging in the text-clean/outlier/
# value-mapping/validation machinery it never calls — "core" is always
# embedded, "steps" are embedded only for the step names actually active on
# this plan's node(s) (see emitters.py's _step_helper_key/_step_helper_selector).
_MODULAR_SPECS: Dict[str, dict] = {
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
        "core": [
            # compile_schema_pipeline / _compile_ui_step (the UI-shaped
            # schema_pipeline -> compiled-op compiler) are not here: whenever
            # the emitter can resolve ops at export time it bakes the result
            # into "compiled", and resolve_compiled_ops returns on that
            # branch without ever reaching the compiler. See "fallback_only"
            # for the case where it can't.
            "SCHEMA_VERSION", "UnsupportedSchemaVersion", "SchemaOpError",
            "_coerce_bool", "_strict", "_normalize_op",
            "resolve_compiled_ops", "_require_columns", "apply_schema_op",
            "EXECUTION_ORDER", "_order_ops", "execute_schema_editor",
        ],
        # Keys double as both the step map and the real _OP_HANDLERS keys —
        # order here is EXECUTION_ORDER's, purely for readable, stable output.
        # _normalize_op's own "cast" branch (always embedded, in core) calls
        # _map_ui_dtype too, but only when handed an op with op["op"]=="cast"
        # — which only happens when "cast" is actually among this node's
        # resolved ops — so it's a "cast"-step dependency, not core, despite
        # being reachable from a core function.
        "steps": {
            "rename": ["_apply_rename"],
            "drop": ["_apply_drop"],
            "duplicate": ["_apply_duplicate"],
            "cast": ["UI_DTYPE_ALIASES", "_map_ui_dtype", "_parse_bool_series", "_cast_series", "_apply_cast"],
            "reorder": ["_apply_reorder"],
            "sort": ["_apply_sort"],
            "rank": ["_apply_rank"],
            "calculate": [
                "_UNSAFE_CALCULATE_EXPR", "_ALLOWED_CALCULATE_BINOPS", "_ALLOWED_CALCULATE_UNARYOPS",
                "_validate_calculate_ast", "_parse_calculate_expression", "_expression_has_string_literal",
                "_series_for_concat", "_numeric_operand", "_apply_numeric_binop",
                "_eval_calculate_ast", "_eval_calculate_expression", "_apply_calculate",
            ],
        },
        # Embedded only for a selector of None — the emitter couldn't resolve
        # this node's ops at export time (unparseable, or an empty pipeline),
        # so it passes the raw config through and resolve_compiled_ops has to
        # run the real UI-step compiler at runtime to fail, or succeed,
        # exactly the way the live node does.
        "fallback_only": ["UI_STEP_TO_OP", "UI_DTYPE_ALIASES", "_map_ui_dtype",
                          "_step_is_enabled", "_compile_ui_step", "compile_schema_pipeline"],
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
    "train": '''
def _train_resolve_target_column(form_data, upstream_target=None):
    """
    Mirrors _resolve_target_column() in train.py. The original falls back to
    walking parents for an ml_config target; that needs live NodeItem rows, so
    the export resolves it at save time and passes it in.
    """
    target = _pick(form_data, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    if upstream_target:
        return str(upstream_target)
    raise ValueError("target_column is required.")


def _train_resolve_feature_columns(df, target, upstream_features=None):
    """Mirrors _resolve_feature_columns() in train.py (see note above)."""
    if upstream_features:
        return [str(c) for c in upstream_features if str(c) in df.columns and str(c) != target]
    return [
        c
        for c in df.columns
        if c != target and pd.api.types.is_numeric_dtype(df[c])
    ]


def run_train(
    train_df,
    form_data,
    upstream_target=None,
    upstream_features=None,
    valid_df=None,
):
    """
    Mirrors execute_train() in train.py, minus the model/parquet persistence
    and the training-curve figure. The fitted model is returned as a plain
    object for the downstream predict / evaluate / feature-rank steps to use,
    which is what the Wagtail Document round-trip existed to achieve.

    Returns (fitted model, train_config, training_metrics).
    """
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    if not task_type:
        raise ValueError('task_type must be "classification" or "regression".')

    target = _train_resolve_target_column(form_data, upstream_target)
    feature_cols = _train_resolve_feature_columns(train_df, target, upstream_features)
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

    parts = [(n, _get_toplevel_source(mod, n)) for n in names]

    handler_dict_name = spec.get("handler_dict_name")
    if handler_dict_name and active_steps:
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
    registered). For a modular type (cleaning, schema_editor), ``selector``
    restricts embedding to that set of step/op names — None means "every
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
