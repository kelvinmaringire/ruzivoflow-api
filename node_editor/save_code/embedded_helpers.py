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
from typing import Dict, List, Sequence, Tuple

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
    "cleaning": [
        ("node_editor.utils.data.cleaning", "_coerce_bool"),
        ("node_editor.utils.data.cleaning", "_step_is_enabled"),
        ("node_editor.utils.data.cleaning", "_normalize_case_mode"),
        ("node_editor.utils.data.cleaning", "_column_name_list"),
        ("node_editor.utils.data.cleaning", "_string_like_columns"),
        ("node_editor.utils.data.cleaning", "_text_clean_target_columns"),
        ("node_editor.utils.data.cleaning", "_numeric_columns"),
        ("node_editor.utils.data.cleaning", "_to_snake_case"),
        ("node_editor.utils.data.cleaning", "_step_duplicates"),
        ("node_editor.utils.data.cleaning", "_step_missing_values"),
        ("node_editor.utils.data.cleaning", "_clean_text_series"),
        ("node_editor.utils.data.cleaning", "_step_text_clean"),
        ("node_editor.utils.data.cleaning", "_step_column_names"),
        ("node_editor.utils.data.cleaning", "_iqr_mask"),
        ("node_editor.utils.data.cleaning", "_step_outliers"),
        ("node_editor.utils.data.cleaning", "_split_mapping_from"),
        ("node_editor.utils.data.cleaning", "_coerce_mapped_to"),
        ("node_editor.utils.data.cleaning", "_value_mapping_from_raw"),
        ("node_editor.utils.data.cleaning", "_value_mapping_to_raw"),
        ("node_editor.utils.data.cleaning", "_step_value_mapping"),
        ("node_editor.utils.data.cleaning", "_validation_rule_kind"),
        ("node_editor.utils.data.cleaning", "_rule_mask_invalid"),
        ("node_editor.utils.data.cleaning", "_validation_rules_list"),
        ("node_editor.utils.data.cleaning", "_validation_invalid_action"),
        ("node_editor.utils.data.cleaning", "_step_validation"),
        ("node_editor.utils.data.cleaning", "_run_pipeline"),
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
    "schema_editor": [
        ("node_editor.utils.data.schema_editor", "SCHEMA_VERSION"),
        ("node_editor.utils.data.schema_editor", "EXECUTION_ORDER"),
        ("node_editor.utils.data.schema_editor", "UI_STEP_TO_OP"),
        ("node_editor.utils.data.schema_editor", "UI_DTYPE_ALIASES"),
        ("node_editor.utils.data.schema_editor", "UnsupportedSchemaVersion"),
        ("node_editor.utils.data.schema_editor", "SchemaOpError"),
        ("node_editor.utils.data.schema_editor", "_coerce_bool"),
        ("node_editor.utils.data.schema_editor", "_step_is_enabled"),
        ("node_editor.utils.data.schema_editor", "_map_ui_dtype"),
        ("node_editor.utils.data.schema_editor", "_strict"),
        ("node_editor.utils.data.schema_editor", "_normalize_op"),
        ("node_editor.utils.data.schema_editor", "_compile_ui_step"),
        ("node_editor.utils.data.schema_editor", "compile_schema_pipeline"),
        ("node_editor.utils.data.schema_editor", "resolve_compiled_ops"),
        ("node_editor.utils.data.schema_editor", "_require_columns"),
        ("node_editor.utils.data.schema_editor", "_apply_rename"),
        ("node_editor.utils.data.schema_editor", "_apply_drop"),
        ("node_editor.utils.data.schema_editor", "_apply_duplicate"),
        ("node_editor.utils.data.schema_editor", "_parse_bool_series"),
        ("node_editor.utils.data.schema_editor", "_cast_series"),
        ("node_editor.utils.data.schema_editor", "_apply_cast"),
        ("node_editor.utils.data.schema_editor", "_apply_reorder"),
        ("node_editor.utils.data.schema_editor", "_apply_sort"),
        ("node_editor.utils.data.schema_editor", "_apply_rank"),
        ("node_editor.utils.data.schema_editor", "_UNSAFE_CALCULATE_EXPR"),
        ("node_editor.utils.data.schema_editor", "_ALLOWED_CALCULATE_BINOPS"),
        ("node_editor.utils.data.schema_editor", "_ALLOWED_CALCULATE_UNARYOPS"),
        ("node_editor.utils.data.schema_editor", "_validate_calculate_ast"),
        ("node_editor.utils.data.schema_editor", "_parse_calculate_expression"),
        ("node_editor.utils.data.schema_editor", "_expression_has_string_literal"),
        ("node_editor.utils.data.schema_editor", "_series_for_concat"),
        ("node_editor.utils.data.schema_editor", "_numeric_operand"),
        ("node_editor.utils.data.schema_editor", "_apply_numeric_binop"),
        ("node_editor.utils.data.schema_editor", "_eval_calculate_ast"),
        ("node_editor.utils.data.schema_editor", "_eval_calculate_expression"),
        ("node_editor.utils.data.schema_editor", "_apply_calculate"),
        ("node_editor.utils.data.schema_editor", "_OP_HANDLERS"),
        ("node_editor.utils.data.schema_editor", "apply_schema_op"),
        ("node_editor.utils.data.schema_editor", "_order_ops"),
        ("node_editor.utils.data.schema_editor", "execute_schema_editor"),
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


def helper_block(ntype: str) -> str:
    """Render the embedded source block for one node type (empty if none registered)."""
    items = _SOURCE_ITEMS.get(ntype)
    if not items:
        return ""
    parts: List[str] = []
    for mod_path, name in items:
        mod = importlib.import_module(mod_path)
        parts.append(_get_toplevel_source(mod, name))
    extra = _EXTRA_SOURCE.get(ntype)
    if extra:
        parts.append(extra)
    return "\n\n\n".join(parts)


def helper_blocks_for_types(types: Sequence[str]) -> Dict[str, str]:
    """One rendered block per distinct node type in ``types`` that has a registry entry."""
    return {t: helper_block(t) for t in dict.fromkeys(types) if t in _SOURCE_ITEMS}
