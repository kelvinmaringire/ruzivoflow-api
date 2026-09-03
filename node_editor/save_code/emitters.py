"""
Per-node emitters that produce plain, readable Python (not a mini runtime).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from node_editor.save_code.constants import CHART_TYPES, SKIP_TYPES, normalize_type
from node_editor.save_code.form_utils import pick, truthy
from node_editor.utils.data.aggregation import _is_pivot_mode as _agg_is_pivot_mode
from node_editor.utils.data.aggregation import _normalize_op as _agg_normalize_op
from node_editor.utils.data.cleaning import _step_is_enabled as _cleaning_step_is_enabled
from node_editor.utils.data.filter import parse_filter_conditions
from node_editor.utils.data.read_sql import _parse_host
from node_editor.utils.data.schema_editor import resolve_compiled_ops as _resolve_schema_ops
from node_editor.utils.machine_learning.split_data import _normalize_test_size as _split_normalize_test_size
from node_editor.utils.machine_learning.split_data import _normalize_train_size as _split_normalize_train_size
from node_editor.utils.machine_learning.clustering import _normalize_algorithm as _clustering_normalize_algorithm


def _py(value: Any) -> str:
    """Emit a Python literal; strings use double quotes for readable exports."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def _slugify_identifier(text: str) -> str:
    """Turn a node's display name into a safe, readable snake_case identifier."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(text or "")).strip("_").lower()
    if not s:
        s = "node"
    if s[0].isdigit():
        s = f"n_{s}"
    return s


def _safe_name(node_id: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", str(node_id)).strip("_")
    if not name or name[0].isdigit():
        name = f"n_{name}"
    return name


def _filepath(params: dict, *, default: str = "data.json") -> str:
    path = pick(params, "filepath", "path", "file_path", "filePath", default=default)
    return str(path or default)


def _mail_recipients(raw: Any) -> List[str]:
    """send_mail's To/Cc as a plain list, via the node's own parser."""
    from node_editor.utils.mail.smtp import parse_recipients

    return parse_recipients(raw)


def _mail_from_default() -> str:
    from node_editor.utils.mail.smtp import DEFAULT_FROM_ADDRESS

    return DEFAULT_FROM_ADDRESS


def _normalize_mail_attachment_format(raw: Any) -> str:
    from node_editor.utils.miscellaneous.send_mail import normalize_attachment_format

    return normalize_attachment_format(raw)


def _mail_attachment_lines(fmt: str, stem: str, prefix: str, out_var: str) -> Tuple[str, str, str]:
    """(filename, mime_type, the pandas line that writes it) for a send_mail export."""
    from node_editor.utils.miscellaneous.send_mail import TABLE_EXTENSIONS, TABLE_MIME_TYPES

    filename = f"{stem}{TABLE_EXTENSIONS[fmt]}"
    if fmt == "excel":
        write = f"{out_var}.to_excel({prefix}_attachment_path, index=False)"
    elif fmt == "json":
        write = f"{out_var}.to_json({prefix}_attachment_path, orient='records')"
    else:
        write = f"{out_var}.to_csv({prefix}_attachment_path, index=False)"
    return filename, TABLE_MIME_TYPES[fmt], write


def _pairs_to_dict(pairs: Any) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not isinstance(pairs, list):
        return result
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        key = str(pair.get("key") or "").strip()
        value = pair.get("value")
        if key and value is not None and str(value) != "":
            result[key] = str(value)
    return result


def _apply_auth_for_export(
    auth: Any, headers: Dict[str, str], query_params: Dict[str, str], *, headers_var: str
) -> List[str]:
    """
    Mirror rest_api._apply_auth for the export, using whatever auth config
    survived redact() (secret leaf values become "${ENV:key}" placeholders,
    same convention as the read_sql password field). Returns extra comment
    lines when the config couldn't be reconstructed (e.g. an apikey object
    collapsed to a single placeholder string because its field name matched
    SECRET_KEYS wholesale).
    """
    if not isinstance(auth, dict):
        return []
    auth_type = auth.get("type") or "none"
    notes: List[str] = []

    if auth_type in ("bearer", "oauth"):
        token = (
            auth.get("bearerToken") or auth.get("bearer_token")
            or auth.get("oauthToken") or auth.get("oauth_token") or ""
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"
    elif auth_type == "basic":
        username = auth.get("username") or ""
        password = auth.get("password") or ""
        token = auth.get("bearerToken") or auth.get("bearer_token") or ""
        if token:
            headers["Authorization"] = f"JWT {token}"
        elif username and password:
            notes.append("# Basic auth: fill in username/password below, then uncomment.")
            notes.append("# import base64")
            notes.append(
                f"# {headers_var}['Authorization'] = 'Basic ' + "
                "base64.b64encode(f'{username}:{password}'.encode()).decode()"
            )
    elif auth_type == "apikey":
        api_key = auth.get("apiKey") or auth.get("api_key")
        if isinstance(api_key, dict):
            key_name = api_key.get("key") or ""
            key_value = api_key.get("value") or ""
            location = api_key.get("location") or "header"
            if key_name and key_value:
                if location == "query":
                    query_params[key_name] = key_value
                else:
                    headers[key_name] = key_value
        else:
            notes.append(
                "# API key auth was configured but its details were redacted for export -- "
                f"set the header (or query param) manually, e.g. {headers_var}['X-API-Key'] = '<your-key>'"
            )
    return notes


# The only form_data keys run_rest_api can read (rest_api.py's
# _build_request_kwargs / _apply_auth / _normalize_upstream_body_format).
# A keep-list rather than a drop-list because this node's saved formData also
# holds `response` — a full browser snapshot of the last call, plotly figure
# included — and `input_data`, either of which would bloat the export by
# thousands of lines of data the script never reads. tests_save_code re-derives
# this set from the module's AST so it can't drift.
_REST_API_FORM_KEYS = frozenset({
    "method", "url", "headers",
    "queryParams", "query_params",
    "auth",
    "upstream_body_format", "upstreamBodyFormat",
})


def _http_request_lines(
    params: dict, *, force_method: Optional[str] = None, stem: str, out_var: str
) -> List[str]:
    url = pick(params, "url", default="")
    method = force_method or str(pick(params, "method", default="GET") or "GET").upper()
    headers = _pairs_to_dict(pick(params, "headers", default=[]))
    query_params = _pairs_to_dict(pick(params, "queryParams", "query_params", default=[]))
    headers_var = f"{stem}_headers"
    params_var = f"{stem}_params"
    auth_notes = _apply_auth_for_export(
        pick(params, "auth", default={}), headers, query_params, headers_var=headers_var
    )

    lines = [
        f"{stem}_url = {_py(url)}",
        f"{headers_var} = {_py(headers)}",
        f"{params_var} = {_py(query_params)}",
    ]
    lines.extend(auth_notes)
    lines += [
        f"{stem}_response = requests.request({_py(method)}, {stem}_url, "
        f"headers={headers_var}, params={params_var}, timeout=30)",
        f"{stem}_response.raise_for_status()",
        f"{stem}_data = {stem}_response.json()",
        f"{out_var} = pd.json_normalize({stem}_data) if isinstance({stem}_data, (list, dict)) "
        f"else pd.DataFrame({{'value': [{stem}_data]}})",
    ]
    return lines


def _stem_of(var: str) -> str:
    """The `{stem}` half of an emitted `{stem}_df` dataframe variable."""
    return var[:-3] if var.endswith("_df") else var


def _ml_config_expr(params: dict, var_names: Dict[str, str]) -> str:
    """
    The expression a preprocess node should read its upstream ml_config from.

    Prefer the variable the ancestor node actually assigned — ir.py records its
    html_id in _ml_config_html_id — because ml_config is computed from the data:
    Feature Selection's selected_features is derived from the frame's columns
    and its task_type can be inferred from the target's values. Referencing the
    live variable keeps this step consistent with whatever the script just
    loaded. Only when that node isn't in this export does it fall back to the
    literal ir.py resolved at save time.
    """
    hid = pick(params, "_ml_config_html_id")
    var = var_names.get(hid) if hid else None
    if var:
        return f"{_stem_of(var)}_ml_config"
    return _py(params.get("_upstream_ml_config") or {})


def _resolve_pair_vars(
    params: dict,
    incoming: List[str],
    var_names: Dict[str, str],
    *,
    left_key: str,
    right_key: str,
) -> tuple[str, str]:
    """
    Resolve the two upstream dataframe variables for a 2-input node (merge,
    fuzzy_join). Uses the same left/right html_id resolution ir.py already
    computes (params[left_key] / params[right_key], falling back to
    connection order), then looks up each id's ACTUAL emitted variable name —
    never a synthesized guess, which is what produced undefined-variable
    NameErrors before (e.g. df_read_json1785161709366 was never assigned
    anywhere; every node actually wrote to a shared "df").
    """
    left_id = pick(params, left_key) or (incoming[0] if incoming else None)
    right_id = pick(params, right_key) or (incoming[1] if len(incoming) > 1 else None)
    left_var = var_names.get(left_id) if left_id else None
    right_var = var_names.get(right_id) if right_id else None
    if left_var is None:
        left_var = f"df_{_safe_name(left_id)}" if left_id else "df_left"
    if right_var is None:
        right_var = f"df_{_safe_name(right_id)}" if right_id else "df_right"
    return left_var, right_var


_VALID_JOIN_TYPES = frozenset({"inner", "left", "right", "outer"})


def _simple_merge_spec(params: dict) -> Optional[tuple]:
    """
    merge_pair (the embedded helper) exists to cover every conflict_resolution
    mode, manual renames, and output-column filtering merge.py supports —
    but most merge nodes just use the plain default (suffix resolution, keep
    every column), which is exactly what a bare df.merge() call already does.
    Returns (how, left_on, right_on, suffixes) when this node's config is
    provably identical to that default path, so the export can skip ~150
    lines of helper source it would never call. Returns None for anything
    else (drop_left/drop_right/manual resolution, output_columns filtering,
    a non-canonical join_keys shape, multi-input merges, ...), which keeps
    using the full embedded merge_pair — never guess here; a wrong "simple"
    verdict would silently change the merged result.
    """
    if pick(params, "additional_node_item_ids", "additionalNodeItemIds", default=[]):
        return None
    if pick(params, "_additional_html_ids", default=[]):
        return None

    raw_resolution = pick(params, "conflict_resolution", "conflictResolution", default="suffix")
    if isinstance(raw_resolution, dict):
        return None
    if str(raw_resolution).strip().lower() != "suffix":
        return None

    if pick(params, "keep_all_columns", "keepAllColumns", default=True) is False:
        return None

    jk = pick(params, "join_keys", "joinKeys")
    if not (
        isinstance(jk, dict)
        and isinstance(jk.get("left"), list)
        and isinstance(jk.get("right"), list)
        and jk["left"]
        and len(jk["left"]) == len(jk["right"])
    ):
        return None
    left_on = [str(c).strip() for c in jk["left"] if str(c).strip()]
    right_on = [str(c).strip() for c in jk["right"] if str(c).strip()]
    if len(left_on) != len(jk["left"]) or len(left_on) != len(right_on) or not left_on:
        return None

    how = str(pick(params, "how", "join_type", "joinType", default="inner")).strip().lower()
    if how not in _VALID_JOIN_TYPES:
        return None

    suffixes_raw = pick(params, "suffixes")
    if isinstance(suffixes_raw, (list, tuple)) and len(suffixes_raw) >= 2:
        suffixes = (str(suffixes_raw[0]), str(suffixes_raw[1]))
    else:
        left_suf = str(pick(params, "left_suffix", "leftSuffix", default="_left"))
        right_suf = str(pick(params, "right_suffix", "rightSuffix", default="_right"))
        suffixes = (left_suf, right_suf)
    if suffixes[0] == suffixes[1]:
        return None

    return how, left_on, right_on, suffixes


def _cleaning_active_steps(params: dict) -> FrozenSet[str]:
    """
    Which cleaning_pipeline step names are actually enabled — cleaning.py's
    _run_pipeline dispatches to each step's handler via a plain if/elif
    chain (lazy name lookup), so a step whose name never appears here is
    provably never called and its handler doesn't need to be embedded.
    Uses the real _step_is_enabled so "enabled" gets exactly the same
    true/false coercion as the live node.
    """
    pipeline = pick(params, "cleaning_pipeline", "cleaningPipeline", default=[]) or []
    if not isinstance(pipeline, list):
        return frozenset()
    return frozenset(
        str(item["step"])
        for item in pipeline
        if isinstance(item, dict) and item.get("step") and _cleaning_step_is_enabled(item)
    )


def _schema_editor_resolved(params: dict) -> Tuple[Optional[list], FrozenSet[str]]:
    """
    Resolve this node's compiled ops via the real resolve_compiled_ops() at
    export time (pure — same UI-step compiler the live node uses), so the
    export can bake the already-resolved op list straight in and skip
    embedding the ~100-line UI-step compiler that produced it. Returns
    (None, frozenset()) when resolution isn't safely predictable here (an
    unparseable pipeline) — callers fall back to the raw config + full
    embedded block, same as before this optimization existed.
    """
    try:
        ops = _resolve_schema_ops(params)
    except Exception:
        return None, frozenset()
    if not isinstance(ops, list) or not ops:
        return None, frozenset()
    active = frozenset(str(op["op"]) for op in ops if isinstance(op, dict) and op.get("op"))
    if not active:
        return None, frozenset()
    return ops, active


def _simple_aggregation_spec(params: dict) -> Optional[Tuple[List[str], Dict[str, Tuple[str, str]]]]:
    """
    run_aggregation exists to cover pivot mode, custom expressions, time
    bucketing, and post-aggregation filter/sort/limit — but a plain groupby
    with named agg rules and none of those extras is exactly what
    df.groupby(...).agg(...) already does. Returns (group_by, {output_name:
    (column, op)}) when provably reducible to that, using aggregation.py's
    own _is_pivot_mode/_normalize_op so op-name canonicalization ("avg" ->
    "mean") matches the live node exactly. Returns None for anything else,
    which keeps using the full embedded run_aggregation.
    """
    if truthy(pick(params, "custom_expressions", "customExpressions", default=[])):
        return None
    if _agg_is_pivot_mode(params):
        return None
    if pick(params, "time_bucket_column", "timeBucketColumn") or pick(params, "time_bucket", "timeBucket"):
        return None
    if pick(params, "post_aggregation_filter", "postAggregationFilter"):
        return None
    if pick(params, "sort_column", "sortColumn"):
        return None
    limit = pick(params, "limit_rows", "limitRows")
    if limit is not None and str(limit).strip() != "":
        return None

    group_by = pick(params, "group_by", "groupBy")
    if group_by is None:
        return None
    if isinstance(group_by, str):
        group_by = [group_by] if group_by.strip() else []
    else:
        group_by = [str(c) for c in group_by if c is not None and str(c).strip()]
    if not group_by:
        return None

    rules = pick(params, "aggregation_rules", "aggregationRules")
    if not isinstance(rules, list) or not rules:
        return None

    named: Dict[str, Tuple[str, str]] = {}
    for rule in rules:
        if not isinstance(rule, dict):
            return None
        col = rule.get("column")
        if not col:
            return None
        try:
            op = _agg_normalize_op(rule.get("operation"))
        except ValueError:
            return None
        out = pick(rule, "output_column", "outputColumn") or f"{col}_{op}"
        name = str(out).strip()
        base, suffix = name, 0
        while name in named:
            suffix += 1
            name = f"{base}_{suffix}"
        named[name] = (str(col), op)

    if not named:
        return None
    return group_by, named


def _simple_split_data_spec(params: dict) -> Optional[Dict[str, Any]]:
    """
    run_split_data's only behavior a plain train_test_split() call can't
    reproduce is stratification — and that only ever triggers when a
    stratify target is actually configured (stratify_mode != "none" and a
    stratify/target column is set); every other branch in the real function
    (data-dependent class-balance checks, task-type detection) only runs
    inside that same guard, so "no stratify target configured" is provable
    from config alone, no dataframe needed. Returns the resolved
    train_test_split kwargs (using the exact same fraction/percent/sample-
    count normalization split_data.py uses) when safe, else None — including
    when a value fails to normalize, so a bad test_size still surfaces as a
    runtime error in the exported script instead of breaking Save Code's
    export generation itself.
    """
    mode = str(pick(params, "stratify_mode", "stratifyMode", default="auto")).strip().lower()
    if mode not in ("auto", "none", "column"):
        # Real split_data.py raises for an unrecognized mode — fall back so
        # the exported script surfaces that same error, not a silent bypass.
        return None
    if mode == "column":
        # "column" mode always requires (and validates) a stratify column —
        # never a plain-split equivalent, whether or not one is configured.
        return None
    stratify_col = pick(params, "stratify_column", "stratifyColumn", "target_column", "targetColumn")
    if mode == "auto" and stratify_col:
        # Whether "auto" actually stratifies depends on the live data (task-
        # type detection, class balance) — not decidable from config alone.
        return None

    random_state = pick(params, "random_state", "randomState", default=42)
    kwargs: Dict[str, Any] = {
        "random_state": int(random_state) if random_state is not None else None,
        "shuffle": truthy(pick(params, "shuffle", default=True)),
    }
    try:
        train_size_val = _split_normalize_train_size(pick(params, "train_size", "trainSize"))
        if train_size_val is not None:
            kwargs["train_size"] = train_size_val
        else:
            kwargs["test_size"] = _split_normalize_test_size(
                pick(params, "test_size", "testSize", default=0.25)
            )
    except (TypeError, ValueError):
        return None
    return kwargs


# form_data keys the clustering block reads no matter which algorithm runs
# (_id_column, _ignored_columns, _resolve_feature_columns, _cluster_label_name,
# run_clustering), then the keys only one algorithm's branch of
# _build_clusterer / _cluster_config_from_form ever looks at. The node panel
# writes every field on every save, so a kmeans node arrives carrying eps,
# linkage, threshold and the rest — emitting those into the script states
# settings that provably cannot affect its output.
# tests_save_code re-derives both tables from clustering.py's AST, so they
# cannot drift from what the code actually reads.
_CLUSTERING_COMMON_KEYS = frozenset({
    "algorithm",
    "cluster_label_column", "clusterLabelColumn",
    "feature_columns", "featureColumns",
    "id_column", "idColumn",
    "exclude_columns", "excludeColumns", "ignored_columns", "ignoredColumns",
    "scale_features", "scaleFeatures",
})
_CLUSTERING_ALGO_KEYS = {
    "kmeans": frozenset({
        "n_clusters", "nClusters", "random_state", "randomState",
        "max_iter", "maxIter", "kmeans_algorithm", "kmeansAlgorithm",
    }),
    "dbscan": frozenset({"eps", "min_samples", "minSamples", "metric"}),
    "agglomerative": frozenset({
        "linkage", "distance_threshold", "distanceThreshold", "n_clusters", "nClusters",
    }),
    "birch": frozenset({
        "threshold", "branching_factor", "branchingFactor", "n_clusters", "nClusters",
    }),
}


def _clustering_form_data(params: dict) -> dict:
    """
    This node's config, minus the settings its algorithm can't read.

    Resolved with clustering.py's own _normalize_algorithm, so "which branch
    runs" is decided exactly as the node decides it — including its aliases
    (k-means, hierarchical, agg) and the kmeans default for a missing value.
    An algorithm the node would reject falls back to passing everything
    through, so the export still raises the identical error.
    """
    raw = {k: v for k, v in params.items() if not str(k).startswith("_")}
    try:
        algorithm = _clustering_normalize_algorithm(raw.get("algorithm"))
    except Exception:
        return raw
    keep = _CLUSTERING_COMMON_KEYS | _CLUSTERING_ALGO_KEYS[algorithm]
    return {k: v for k, v in raw.items() if k in keep}


def _step_helper_key(
    ntype: str,
    params: dict,
    *,
    model_stem: Optional[str] = None,
    prep_stem: Optional[str] = None,
    holdout_stem: Optional[str] = None,
    data_var: Optional[str] = None,
) -> Tuple[Optional[str], Optional[FrozenSet[str]]]:
    """
    Which embedded_helpers.py block (if any) this step's own emitted lines
    actually call, and — for modular types (cleaning, schema_editor) — which
    step/op names within it. (None, None) means the step is fully
    self-contained (nothing configured, or reducible to plain pandas/sklearn
    calls), so generate.py shouldn't drag in that block's verbatim source
    (or the imports only its internals need) for a node that never calls
    it. A selector of None (with a real key) means "the full block" — used
    when narrowing isn't safely possible. Single source of truth, used both
    to decide what code emit_step writes and what generate.py embeds for it.
    """
    if ntype == "filter":
        return ("filter", None) if parse_filter_conditions(params) else (None, None)
    if ntype == "cleaning":
        steps = _cleaning_active_steps(params)
        return ("cleaning", steps) if steps else (None, None)
    if ntype == "schema_editor":
        resolved_ops, active_ops = _schema_editor_resolved(params)
        if resolved_ops is None:
            # Unparseable config — full block, raw params passed through,
            # so the exported script raises the same error the live node would.
            return "schema_editor", None
        return "schema_editor", active_ops
    if ntype == "merge":
        return (None, None) if _simple_merge_spec(params) is not None else ("merge", None)
    if ntype == "aggregation":
        return (None, None) if _simple_aggregation_spec(params) is not None else ("aggregation", None)
    if ntype == "split_data":
        return (None, None) if _simple_split_data_spec(params) is not None else ("split_data", None)
    if ntype == "feature_rank":
        # Without a model-producing node in this export there is nothing to
        # read importances from, so the step stays a placeholder and its block
        # must not be embedded.
        return ("feature_rank", None) if model_stem else (None, None)
    if ntype == "evaluation":
        # Needs all three: the model, the fitted preprocessor to transform the
        # holdout with, and the holdout rows themselves.
        usable = bool(model_stem and prep_stem and holdout_stem)
        return ("evaluation", None) if usable else (None, None)
    if ntype == "predict":
        # Needs a model and rows to score. The preprocessor is optional — the
        # node only reaches for it when the frame lacks the model's feature
        # columns, and raises the same error as the live node if it's absent.
        usable = bool(model_stem and data_var)
        return ("predict", None) if usable else (None, None)
    if ntype in {
        "fuzzy_join", "condition_router", "clustering",
        "feature_select", "preprocess", "train", "rest_api", "text_loader",
        "text_cleaner", "tokenizer", "text_embedding", "text_classification",
        "sentiment_analysis", "similarity_search", "ner", "save_document",
    }:
        return ntype, None
    return None, None


def emit_step(
    node: dict,
    *,
    params: Optional[dict] = None,
    incoming: Optional[List[str]] = None,
    in_var: Optional[str] = None,
    out_var: str = "df",
    var_names: Optional[Dict[str, str]] = None,
    model_stem: Optional[str] = None,
    prep_stem: Optional[str] = None,
    holdout_stem: Optional[str] = None,
) -> List[str]:
    """
    Emit readable lines for one step.

    in_var: this node's single upstream dataframe variable (None for source
        nodes like readers/API calls that don't consume upstream data).
    out_var: this node's own dataframe variable — unique per node (derived
        from its display name, deduplicated across the workflow) so a
        multi-branch workflow (e.g. two Read JSON nodes feeding a Merge)
        doesn't collide on one shared generic "df".
    var_names: node-id -> dataframe-variable map, for nodes with more than
        one upstream input (merge, fuzzy_join) to resolve a specific parent
        by id rather than by list position.
    """
    params = params or {}
    incoming = incoming or []
    var_names = var_names or {}
    ntype = normalize_type(node.get("type", ""))
    label = node.get("name") or node.get("id") or ntype
    lines: List[str] = [f"# {label}"]

    OUT = out_var
    STEM = OUT[:-3] if OUT.endswith("_df") else OUT
    # Transform nodes always have an upstream frame in a well-formed graph;
    # this fallback only avoids a raw NameError if a node is disconnected.
    IN = in_var if in_var is not None else "pd.DataFrame()"

    if ntype == "read_csv":
        path = _filepath(params, default="data.csv")
        lines += [
            f"{STEM}_filepath = {_py(path)}",
            f"{OUT} = pd.read_csv({STEM}_filepath)",
        ]
    elif ntype == "read_excel":
        path = _filepath(params, default="data.xlsx")
        requested_sheet = pick(params, "sheet_name", default=None)
        lines += [
            f"{STEM}_filepath = {_py(path)}",
            f"{STEM}_excel_file = pd.ExcelFile({STEM}_filepath)",
        ]
        # read_excel.py falls back to the first sheet when the configured
        # sheet_name isn't present in the file — mirror that instead of
        # letting pandas default (which silently reads the first sheet only
        # when sheet_name is left unset, not when it's set but wrong).
        if requested_sheet:
            lines.append(
                f"{STEM}_sheet_name = {_py(requested_sheet)} if {_py(requested_sheet)} "
                f"in {STEM}_excel_file.sheet_names else {STEM}_excel_file.sheet_names[0]"
            )
        else:
            lines.append(f"{STEM}_sheet_name = {STEM}_excel_file.sheet_names[0]")
        lines += [
            f"{OUT} = pd.read_excel({STEM}_excel_file, sheet_name={STEM}_sheet_name)",
            f"{OUT} = {OUT}.astype(str)  # read_excel node casts every column to string",
        ]
    elif ntype == "read_json":
        path = _filepath(params, default="data.json")
        # read_json.py builds the DataFrame from json.load(...) directly, not
        # pd.read_json() — the latter auto-converts date-like columns and
        # numeric-looking strings, which can silently change dtypes/values
        # compared to what the real node produced.
        lines += [
            f"{STEM}_filepath = {_py(path)}",
            f"with open({STEM}_filepath) as {STEM}_f:",
            f"    {STEM}_json_data = json.load({STEM}_f)",
            f"{OUT} = pd.DataFrame({STEM}_json_data)",
        ]
    elif ntype == "text_loader":
        path = _filepath(params, default="document.pdf")
        # Only the fields load_text_document actually reads. Passing the whole
        # params dict would bake file_id and the preview row count into the
        # export, neither of which means anything outside the editor.
        config = {
            key: params.get(key)
            for key in (
                "split_mode", "chunk_size", "chunk_overlap",
                "strip_whitespace", "drop_empty_segments",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_filepath = {_py(path)}",
            f"{STEM}_config = {_py(config)}",
            f"{OUT} = load_text_document({STEM}_filepath, {STEM}_config)",
        ]
    elif ntype == "text_cleaner":
        # apply_text_cleaner takes the form_data dict whole, so the emitted
        # config is that dict minus the editor-only keys. Passing it through
        # rather than unpacking it into arguments is what keeps the export's
        # operation ordering identical to the live node's.
        config = {
            key: params.get(key)
            for key in (
                "operations", "text_columns", "extra_stopwords",
                "output_mode", "output_suffix",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_config = {_py(config)}",
            f"{OUT}, {STEM}_stats = apply_text_cleaner({IN}, {STEM}_config)",
            f'print(f"cleaned {{len({STEM}_stats[\'columns_cleaned\'])}} column(s), '
            f'{{{STEM}_stats[\'characters_removed\']}} characters removed")',
        ]
    elif ntype == "tokenizer":
        config = {
            key: params.get(key)
            for key in (
                "mode", "text_column", "output_mode", "output_column",
                "num_merges", "include_punctuation", "include_whitespace",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_config = {_py(config)}",
            f"{OUT}, {STEM}_stats = apply_tokenizer({IN}, {STEM}_config)",
            f'print(f"{{{STEM}_stats[\'total_tokens\']}} tokens, '
            f'{{{STEM}_stats[\'unique_tokens\']}} unique")',
        ]
    elif ntype == "text_embedding":
        config = {
            key: params.get(key)
            for key in (
                "provider", "text_column", "dimensions", "spacy_model", "pooling",
                "output_mode", "output_column", "normalize",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_config = {_py(config)}",
            # No key, no network, no service: the spacy provider loads a local
            # pipeline, so this export reproduces the live node's vectors
            # exactly rather than approximating them.
            f"{OUT}, {STEM}_stats = apply_text_embedding({IN}, {STEM}_config)",
            f'print(f"embedded {{{STEM}_stats[\'rows_embedded\']}} rows into '
            f'{{{STEM}_stats[\'dimensions\']}} dimensions")',
        ]
    elif ntype == "text_classification":
        config = {
            key: params.get(key)
            for key in (
                "method", "classification_type", "labels", "text_column",
                "output_column", "fallback_label", "multilabel_threshold",
                "min_confidence", "include_confidence",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_config = {_py(config)}",
            f"{OUT}, {STEM}_stats = apply_text_classification({IN}, {STEM}_config)",
            f'print({STEM}_stats["label_counts"])',
        ]
    elif ntype == "sentiment_analysis":
        config = {
            key: params.get(key)
            for key in (
                "scale", "text_column", "output_column", "neutral_band",
                "strong_band", "spacy_model", "extra_lexicon",
                "include_score", "include_polarity",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_config = {_py(config)}",
            f"{OUT}, {STEM}_stats = apply_sentiment_analysis({IN}, {STEM}_config)",
            f'print({STEM}_stats["label_counts"])',
        ]
    elif ntype == "similarity_search":
        config = {
            key: params.get(key)
            for key in (
                "query", "metric", "text_column", "vector_column", "top_k",
                "min_similarity", "output_column", "include_rank",
                "spacy_model", "pooling",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_config = {_py(config)}",
            f"{OUT}, {STEM}_stats = apply_similarity_search({IN}, {STEM}_config)",
            f'print(f"{{{STEM}_stats[\'returned_rows\']}} of '
            f'{{{STEM}_stats[\'corpus_rows\']}} rows, best '
            f'{{{STEM}_stats[\'best_similarity\']}}")',
        ]
    elif ntype == "save_document":
        config = {
            key: params.get(key)
            for key in (
                "format", "text_column", "heading_column", "title",
                "page_break_between_sections",
            )
            if params.get(key) is not None
        }
        stem = str(
            pick(params, "file_name", "filename", default="document") or "document",
        )
        for extension in (".txt", ".pdf", ".docx"):
            if stem.lower().endswith(extension):
                stem = stem[: -len(extension)]
                break
        # A terminal node still passes its frame along, so a later step in the
        # same script can carry on from it exactly as the canvas does.
        lines += [
            f"{OUT} = {IN}",
            f"{STEM}_config = {_py(config)}",
            f"{STEM}_bytes, {STEM}_stats = build_document({OUT}, {STEM}_config)",
            f"{STEM}_path = {_py(stem)} + {STEM}_stats[\"extension\"]",
            f'with open({STEM}_path, "wb") as handle:',
            f"    handle.write({STEM}_bytes)",
            f'print(f"Wrote {{{STEM}_path}} ({{{STEM}_stats[\'bytes\']}} bytes)")',
        ]
    elif ntype == "ner":
        config = {
            key: params.get(key)
            for key in (
                "output_mode", "text_column", "entity_types", "extra_entities",
                "spacy_model", "use_spacy_labels", "case_sensitive",
                "keep_rows_without_entities", "column_prefix", "output_column",
            )
            if params.get(key) is not None
        }
        lines += [
            f"{STEM}_config = {_py(config)}",
            f"{OUT}, {STEM}_stats = apply_ner({IN}, {STEM}_config)",
            f'print({STEM}_stats["type_counts"])',
        ]
    elif ntype == "read_sql":
        db_type = pick(params, "db_type", default="postgresql")
        drivername = {"postgresql": "postgresql+psycopg2", "mysql": "mysql+pymysql"}.get(
            db_type, "postgresql+psycopg2"
        )
        default_port = {"postgresql": 5432, "mysql": 3306}.get(db_type, 5432)
        # The Host field may hold a bare host, "host:port", or a full URL
        # (e.g. "https://ruzivoflow.com/") — mirror _build_engine's parsing
        # so the emitted code connects the same way the live workflow does.
        # (No loopback rewrite here: that only applies to the server's own
        # Docker network, not to the user's machine running this script.)
        raw_host = pick(params, "host", default="localhost")
        host, embedded_port = _parse_host(raw_host)
        host = host or "localhost"
        port = embedded_port or pick(params, "port", default=default_port)
        database = pick(params, "database", default="")
        username = pick(params, "username", default="")
        query = pick(params, "query", default="")
        table = pick(params, "table", default="")
        # password is already redacted to "${ENV:password}" by ir.py's redact()
        # before params reach this emitter, same as every other secret-like field.
        password = pick(params, "password", default="")
        lines += [
            f"{STEM}_host = {_py(host)}",
            f"{STEM}_port = {_py(port)}",
            f"{STEM}_database = {_py(database)}",
            f"{STEM}_username = {_py(username)}",
            f"{STEM}_password = {_py(password)}  # fill in your password",
            f"{STEM}_engine = create_engine(",
            "    URL.create(",
            f"        drivername={_py(drivername)},",
            f"        username={STEM}_username,",
            f"        password={STEM}_password,",
            f"        host={STEM}_host,",
            f"        port={STEM}_port,",
            f"        database={STEM}_database,",
            "    )",
            ")",
        ]
        if query:
            lines.append(f"{OUT} = pd.read_sql({_py(query)}, con={STEM}_engine)")
        else:
            lines.append(f"{OUT} = pd.read_sql_table({_py(table or 'table_name')}, con={STEM}_engine)")
    elif ntype == "write_sql":
        # Same connection block as read_sql above (identical fields, same
        # _parse_host handling), then to_sql instead of read_sql. The
        # re-read afterwards is the node's actual output contract, not a
        # convenience: downstream steps consume the destination table as it
        # stands after the write, not just the rows this step sent.
        db_type = pick(params, "db_type", default="postgresql")
        drivername = {"postgresql": "postgresql+psycopg2", "mysql": "mysql+pymysql"}.get(
            db_type, "postgresql+psycopg2"
        )
        default_port = {"postgresql": 5432, "mysql": 3306}.get(db_type, 5432)
        raw_host = pick(params, "host", default="localhost")
        host, embedded_port = _parse_host(raw_host)
        host = host or "localhost"
        port = embedded_port or pick(params, "port", default=default_port)
        database = pick(params, "database", default="")
        username = pick(params, "username", default="")
        password = pick(params, "password", default="")
        table = str(pick(params, "table", "target_table", default="") or "table_name")
        if_exists = str(pick(params, "if_exists", default="append") or "append").lower()
        if if_exists not in {"append", "replace", "fail"}:
            if_exists = "append"
        chunksize = pick(params, "chunksize", default=None) or None
        lines += [
            f"{STEM}_host = {_py(host)}",
            f"{STEM}_port = {_py(port)}",
            f"{STEM}_database = {_py(database)}",
            f"{STEM}_username = {_py(username)}",
            f"{STEM}_password = {_py(password)}  # fill in your password",
            f"{STEM}_table = {_py(table)}",
            f"{STEM}_engine = create_engine(",
            "    URL.create(",
            f"        drivername={_py(drivername)},",
            f"        username={STEM}_username,",
            f"        password={STEM}_password,",
            f"        host={STEM}_host,",
            f"        port={STEM}_port,",
            f"        database={STEM}_database,",
            "    )",
            ")",
        ]
        if if_exists == "replace":
            lines.append(
                f"# if_exists={_py(if_exists)} DROPS {STEM}_table and recreates it — "
                "every row already in it is lost."
            )
        lines += [
            f"{IN}.to_sql(",
            f"    {STEM}_table,",
            f"    con={STEM}_engine,",
            f"    if_exists={_py(if_exists)},",
            "    index=False,",
            f"    chunksize={_py(chunksize)},",
            ")",
            f"print('write_sql wrote', len({IN}), 'row(s) to', {STEM}_table)",
        ]
        if truthy(pick(params, "return_full_table", default=True)):
            lines.append(f"{OUT} = pd.read_sql_table({STEM}_table, con={STEM}_engine)")
        else:
            lines.append(f"{OUT} = {IN}  # return_full_table is off — pass the written rows through")
    elif ntype == "get_api":
        # get_api is GET-only (see get_api._build_get_request_kwargs) — replay
        # the live request instead of dumping the last cached response, so
        # the exported script re-fetches fresh data every time it's run.
        lines += _http_request_lines(params, force_method="GET", stem=STEM, out_var=OUT)
    elif ntype == "filter":
        # Mirrors filter.py's apply_filter_pipeline exactly (see the embedded
        # helper block) instead of a hand-rolled df.loc[...] expression, which
        # missed the real node's dtype-aware equals/compare and its greater
        # gte/lte-only operator set (no strict > / <).
        conditions = parse_filter_conditions(params)
        if conditions:
            lines.append(f"{STEM}_filter_conditions = {_py(conditions)}")
            lines.append(f"{OUT} = apply_filter_pipeline({IN}, {STEM}_filter_conditions)")
        else:
            lines.append(f"{OUT} = {IN}  # No filter conditions configured")
    elif ntype == "cleaning":
        # _run_pipeline (embedded helper block) is the exact function cleaning.py
        # runs — duplicates/missing-values/text-clean/column-names/outliers/
        # value-mapping/validation steps, in the configured order.
        pipeline = pick(params, "cleaning_pipeline", "cleaningPipeline", default=[]) or []
        if not isinstance(pipeline, list):
            pipeline = []
        if pipeline:
            lines.append(f"{STEM}_cleaning_pipeline = {_py(pipeline)}")
            lines.append(f"{OUT}, {STEM}_cleaning_extra = _run_pipeline({IN}, {STEM}_cleaning_pipeline)")
        else:
            lines.append(f"{OUT} = {IN}  # No cleaning_pipeline configured")
    elif ntype == "aggregation":
        simple = _simple_aggregation_spec(params)
        if simple is not None:
            # Plain groupby + named aggs, no pivot/custom-expressions/time-
            # bucketing/post-processing — exactly what df.groupby(...).agg(...)
            # already does, without run_aggregation's ~120-line helper.
            group_by, named = simple
            lines.append(f"{OUT} = {IN}.groupby({_py(group_by)}, dropna=False).agg(**{{")
            for out_name, (col, op) in named.items():
                lines.append(f"    {_py(out_name)}: pd.NamedAgg(column={_py(col)}, aggfunc={_py(op)}),")
            lines.append("}).reset_index()")
        else:
            # run_aggregation (embedded helper block) mirrors aggregate_dataframe:
            # custom_expressions, then pivot or groupby (with correct op-name
            # canonicalization and time bucketing), then post-processing
            # (filter/sort/limit).
            agg_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
            lines.append(f"{STEM}_aggregation_params = {_py(agg_params)}")
            lines.append(f"{OUT} = run_aggregation({IN}, {STEM}_aggregation_params)")
    elif ntype == "flatten":
        cols = pick(params, "nested_columns", "nestedColumns", default=[]) or []
        if isinstance(cols, str):
            cols = [c.strip() for c in cols.split(",") if c.strip()]
        if cols:
            # explode() alone only spreads the list into rows and leaves each
            # element as a single dict-valued cell — mirror flatten.py's
            # flatten_dataframe(), which also spreads each dict's keys into
            # their own columns merged with the parent row.
            lines.append(f"{OUT} = {IN}")
            lines.append(f"for {STEM}_col in {_py(list(cols))}:")
            lines.append(f"    if {STEM}_col in {OUT}.columns:")
            lines.append(f"        {OUT} = {OUT}.explode({STEM}_col, ignore_index=True)")
            lines.append(
                f"        {STEM}_expanded = pd.json_normalize({OUT}.pop({STEM}_col)"
                ".apply(lambda v: v if isinstance(v, dict) else {}))"
            )
            lines.append(
                f"        {OUT} = pd.concat([{OUT}.reset_index(drop=True), "
                f"{STEM}_expanded.reset_index(drop=True)], axis=1)"
            )
        else:
            lines.append(f"{OUT} = {IN}  # No nested_columns configured")
    elif ntype == "inspect":
        # Read-only profiling node — passes data through unchanged.
        lines += [
            f"{OUT} = {IN}",
            f"print('shape:', {OUT}.shape)",
            f"print({OUT}.dtypes)",
            f"print({OUT}.head())",
        ]
    elif ntype == "schema_editor":
        # execute_schema_editor (embedded helper block) is the exact real
        # function — rename/drop/duplicate/cast/reorder/sort/rank/calculate —
        # applied in EXECUTION_ORDER.
        schema_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        resolved_ops, active_ops = _schema_editor_resolved(schema_params)
        if resolved_ops is None:
            # Unparseable config — pass the raw params through the full
            # embedded block so the export raises the same error live would.
            lines.append(f"{STEM}_schema_form_data = {_py(schema_params)}")
            lines.append(f"{OUT} = execute_schema_editor({IN}, {STEM}_schema_form_data)")
        elif not active_ops:
            lines.append(f"{OUT} = {IN}  # No schema edits configured")
        else:
            # Bake the already-resolved op list — this skips embedding the
            # ~100-line UI-step compiler that would otherwise be needed just
            # to turn schema_pipeline UI steps into this exact "compiled" shape.
            baked = {"compiled": resolved_ops, "schema_version": schema_params.get("schema_version", 1)}
            lines.append(f"{STEM}_schema_form_data = {_py(baked)}")
            lines.append(f"{OUT} = execute_schema_editor({IN}, {STEM}_schema_form_data)")
    elif ntype == "merge":
        left_var, right_var = _resolve_pair_vars(
            params, incoming, var_names, left_key="_left_html_id", right_key="_right_html_id"
        )
        extra_ids = pick(params, "additional_node_item_ids", "additionalNodeItemIds", default=[]) or []
        lines.append(f"# Merge uses upstream frames ({left_var}, {right_var})")
        if extra_ids or pick(params, "_additional_html_ids", default=[]):
            lines.append(
                "# NOTE: this merge has additional inputs beyond the first pair "
                "(multi-input merge_steps); the export only reproduces the left+right join."
            )
        simple = _simple_merge_spec(params)
        if simple is not None:
            # Default config (suffix conflict resolution, every column kept)
            # is exactly what df.merge() already does — no need for the
            # ~150-line merge_pair helper this node never actually calls.
            how, left_on, right_on, suffixes = simple
            lines.append(
                f"{OUT} = {left_var}.merge({right_var}, how={_py(how)}, "
                f"left_on={_py(left_on)}, right_on={_py(right_on)}, suffixes={_py(suffixes)})"
            )
        else:
            # merge_pair (embedded helper block) is merge.py's exact join
            # function: honors conflict_resolution (suffix/drop_left/
            # drop_right/manual renames), explicit suffixes, and
            # keep_all_columns/output_columns.
            merge_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
            lines.append(f"{STEM}_merge_params = {_py(merge_params)}")
            lines.append(f"{OUT} = merge_pair({left_var}, {right_var}, {STEM}_merge_params)")
    elif ntype == "fuzzy_join":
        # run_fuzzy_join (embedded helper block) reproduces the real
        # preprocessing/blocking/RapidFuzz-scoring/conflict-resolution
        # pipeline for the default "enriched" output mode — the prior
        # emitter didn't perform any matching at all.
        primary_var, lookup_var = _resolve_pair_vars(
            params, incoming, var_names, left_key="_left_html_id", right_key="_right_html_id"
        )
        fuzzy_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        lines += [
            f"# Fuzzy join uses upstream frames ({primary_var}, {lookup_var})",
            "# NOTE: only the default 'enriched' output mode is reproduced here,",
            "# not the 'match_table' debug mode.",
            f"{STEM}_fuzzy_join_params = {_py(fuzzy_params)}",
            f"{OUT} = run_fuzzy_join({primary_var}, {lookup_var}, {STEM}_fuzzy_join_params)",
        ]
    elif ntype == "save_file":
        fmt = str(pick(params, "format", default="") or "").lower().strip()
        lines.append(f"{OUT} = {IN}")
        if fmt not in {"json", "csv", "excel"}:
            # save_file.py raises rather than silently defaulting to csv.
            lines.append(
                f"raise ValueError({_py(f'Invalid format {fmt!r}. Choose json, csv, or excel.')})"
            )
        else:
            stem = pick(params, "file_name", "filename", "filepath", default="workflow_output") or "workflow_output"
            stem = str(stem)
            for ext in (".csv", ".json", ".xlsx", ".xls"):
                if stem.lower().endswith(ext):
                    stem = stem[: -len(ext)]
                    break
            if fmt == "excel":
                lines.append(f"{OUT}.to_excel({_py(stem + '.xlsx')}, index=False)")
            elif fmt == "json":
                lines.append(f"{OUT}.to_json({_py(stem + '.json')}, orient='records')")
            else:
                lines.append(f"{OUT}.to_csv({_py(stem + '.csv')}, index=False)")
    elif ntype == "report":
        # The live node reports on the whole canvas — every node's saved stats,
        # tables and Plotly figures. A flat script has none of that: there is no
        # canvas, no response_data, and the charts were rendered by chart nodes
        # that this export turns into pass-through steps. What IS reproducible
        # is the report's subject (the incoming frame) and its configuration, so
        # the export writes a real, self-contained document of that table rather
        # than pretending to rebuild the full workflow report.
        fmt = str(pick(params, "format", default="pdf") or "pdf").lower()
        if fmt not in {"pdf", "docx"}:
            fmt = "pdf"
        title = pick(params, "title", default="") or "Workflow Report"
        author = pick(params, "author", default="") or ""
        stem = str(pick(params, "file_name", default="") or "report")
        for ext in (".pdf", ".docx"):
            if stem.lower().endswith(ext):
                stem = stem[: -len(ext)]
                break
        lines += [
            f"{OUT} = {IN}",
            f"{STEM}_title = {_py(str(title))}",
            f"{STEM}_author = {_py(str(author))}",
            f"{STEM}_path = {_py(f'{stem}.{fmt}')}",
            "# The canvas report also embeds each chart node's figure and an",
            "# LLM-written summary; neither exists outside the app, so this",
            "# export documents the incoming table instead.",
        ]
        if fmt == "docx":
            lines += [
                "from docx import Document as _DocxDocument",
                f"{STEM}_doc = _DocxDocument()",
                f"{STEM}_doc.add_heading({STEM}_title, 0)",
                f"if {STEM}_author:",
                f"    {STEM}_doc.add_paragraph(f'Prepared by: {{{STEM}_author}}')",
                f"{STEM}_doc.add_paragraph(",
                f"    f'{{len({OUT}):,}} rows x {{len({OUT}.columns)}} columns: '",
                f"    + ', '.join(str(c) for c in {OUT}.columns)",
                ")",
                f"{STEM}_table = {STEM}_doc.add_table(rows=1, cols=len({OUT}.columns))",
                f"{STEM}_table.style = 'Light Grid Accent 1'",
                f"for {STEM}_i, {STEM}_col in enumerate({OUT}.columns):",
                f"    {STEM}_table.rows[0].cells[{STEM}_i].text = str({STEM}_col)",
                f"for _, {STEM}_row in {OUT}.head(15).iterrows():",
                f"    {STEM}_cells = {STEM}_table.add_row().cells",
                f"    for {STEM}_i, {STEM}_col in enumerate({OUT}.columns):",
                f"        {STEM}_cells[{STEM}_i].text = str({STEM}_row[{STEM}_col])",
                f"{STEM}_doc.save({STEM}_path)",
            ]
        else:
            lines += [
                "from reportlab.lib.pagesizes import A4",
                "from reportlab.lib.styles import getSampleStyleSheet",
                "from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table",
                f"{STEM}_styles = getSampleStyleSheet()",
                f"{STEM}_story = [Paragraph({STEM}_title, {STEM}_styles['Title'])]",
                f"if {STEM}_author:",
                f"    {STEM}_story.append(Paragraph(f'Prepared by: {{{STEM}_author}}', {STEM}_styles['Normal']))",
                f"{STEM}_story.append(Spacer(1, 18))",
                f"{STEM}_story.append(Paragraph(",
                f"    f'{{len({OUT}):,}} rows x {{len({OUT}.columns)}} columns',",
                f"    {STEM}_styles['Normal'],",
                "))",
                f"{STEM}_story.append(Spacer(1, 12))",
                f"{STEM}_story.append(Table(",
                f"    [[str(c) for c in {OUT}.columns]]",
                f"    + {OUT}.head(15).astype(str).values.tolist()",
                "))",
                f"SimpleDocTemplate({STEM}_path, pagesize=A4).build({STEM}_story)",
            ]
        lines.append(f"print('report written to', {STEM}_path)")
    elif ntype == "send_mail":
        # The live node sends over SMTP on an app password that belongs to the
        # Ruzivoflow deployment — it is not the script author's to use, and
        # ir.py redacts it out of the export anyway. So this emits the same
        # thing with credentials the reader supplies: smtplib and the standard
        # library's EmailMessage, reading them from the environment so nothing
        # secret is baked into the file.
        to = _mail_recipients(pick(params, "to", default=""))
        cc = _mail_recipients(pick(params, "cc", default=""))
        subject = str(pick(params, "subject", default="") or "Ruzivoflow export")
        body = str(pick(params, "body", default="") or "")
        attach = truthy(pick(params, "attach_output", default=True))

        lines.append(f"{OUT} = {IN}")
        lines += [
            f"{STEM}_to = {_py(to)}",
            f"{STEM}_cc = {_py(cc)}",
            f"{STEM}_subject = {_py(subject)}",
            f"{STEM}_body = {_py(body)}",
            f"{STEM}_from = os.environ.get('MAIL_FROM_ADDRESS', {_py(_mail_from_default())})",
            f"{STEM}_message = EmailMessage()",
            f"{STEM}_message['From'] = {STEM}_from",
            f"{STEM}_message['To'] = ', '.join({STEM}_to)",
            f"if {STEM}_cc:",
            f"    {STEM}_message['Cc'] = ', '.join({STEM}_cc)",
            f"{STEM}_message['Subject'] = {STEM}_subject",
            f"{STEM}_message['Reply-To'] = {STEM}_from",
            f"{STEM}_message.set_content({STEM}_body)",
        ]

        if attach:
            fmt = "csv"
            try:
                fmt = _normalize_mail_attachment_format(pick(params, "attachment_format", default="csv"))
            except ValueError:
                pass
            stem = _slugify_identifier(str(pick(params, "attachment_name", default="") or "attachment"))
            filename, mime_type, write_line = _mail_attachment_lines(fmt, stem, STEM, OUT)
            lines += [
                f"{STEM}_attachment_path = {_py(filename)}",
                write_line,
                f"with open({STEM}_attachment_path, 'rb') as {STEM}_fh:",
                f"    {STEM}_message.add_attachment(",
                f"        {STEM}_fh.read(),",
                f"        maintype={_py(mime_type.split('/')[0])},",
                f"        subtype={_py(mime_type.split('/')[1])},",
                f"        filename={STEM}_attachment_path,",
                "    )",
            ]

        lines += [
            "# SMTP_HOST/SMTP_PORT/SMTP_USER/SMTP_PASSWORD come from the",
            "# environment - an app password, not your account password.",
            f"with smtplib.SMTP(",
            "    os.environ.get('SMTP_HOST', 'smtp.gmail.com'),",
            "    int(os.environ.get('SMTP_PORT', '587')),",
            f") as {STEM}_smtp:",
            f"    {STEM}_smtp.starttls()",
            f"    {STEM}_smtp.login(os.environ['SMTP_USER'], os.environ['SMTP_PASSWORD'])",
            f"    {STEM}_smtp.send_message({STEM}_message)",
            f"print('send_mail sent to', ', '.join({STEM}_to))",
        ]
    elif ntype == "python_code":
        # input_df / output_df are fixed names from the node's own contract
        # (user-written code and AI-generated snippets reference them
        # verbatim — see python_code/sandbox.py) and must not be renamed.
        user_code = pick(params, "code", default="") or ""
        lines.append(f"input_df = {IN}")
        if str(user_code).strip():
            lines.append("# --- user code ---")
            lines.extend(str(user_code).splitlines())
            lines.append("# --- end user code ---")
            lines.append(f"{OUT} = output_df if 'output_df' in dir() else input_df")
        else:
            lines.append(f"{OUT} = input_df  # No user code configured")
    elif ntype == "rest_api":
        # run_rest_api (embedded helper block) mirrors _build_request_kwargs +
        # rest_api()'s execute branch — crucially including the request BODY,
        # which is the upstream table as JSON. The previous export emitted
        # url/headers/params only, so it POSTed nothing and never referenced its
        # own input frame.
        rest_params = {k: v for k, v in params.items() if k in _REST_API_FORM_KEYS}
        lines += [
            f"{STEM}_form_data = {_py(rest_params)}",
            f"{OUT}, {STEM}_response_meta = run_rest_api({IN}, {STEM}_form_data)",
            f"print('rest_api', {STEM}_form_data.get('method') or 'POST', '->',"
            f" {STEM}_response_meta)",
        ]
    elif ntype == "condition_router":
        # resolve_column_value + evaluate_condition (embedded helper block)
        # are the exact functions condition_router.py uses to compute its
        # true/false route. A flat, linear script export can't skip either
        # branch's downstream code the way the live workflow runner does, so
        # this only reports which branch would have been taken; both
        # branches' node code below still runs unconditionally.
        column = pick(params, "column", "filter_column", "filterColumn")
        aggregate = pick(params, "aggregate", "agg", default="first")
        operator = pick(params, "operator", "filter_operator", "filterOperator", default=">=")
        threshold = pick(
            params, "threshold", "value", "filter_value", "filterValue", "right_value", "rightValue"
        )
        router_form_data = {"column": column, "aggregate": aggregate}
        lines += [
            f"{OUT} = {IN}",
            "# NOTE: branching can't be reproduced in a linear script export —",
            "# both downstream paths run unconditionally below; this only reports",
            "# which branch the live workflow would take.",
            f"{STEM}_router_form_data = {_py(router_form_data)}",
            f"{STEM}_router_value, {STEM}_router_source = resolve_column_value({STEM}_router_form_data, df={OUT})",
            f"{STEM}_router_condition_met = evaluate_condition({STEM}_router_value, {_py(operator)}, {_py(threshold)})",
            f"print('condition_router ->', 'true' if {STEM}_router_condition_met else 'false', "
            f"'branch (value =', {STEM}_router_value, ')')",
        ]
    elif ntype in CHART_TYPES:
        # Chart nodes don't transform data — they only render a figure — so
        # the main fidelity gap versus the live node is visual: theme,
        # dropna, and chart-specific styling knobs the previous export
        # ignored. OUT is just IN passed through, matching real behavior.
        lines.append(f"{OUT} = {IN}")
        valid_themes = {
            "plotly_dark", "plotly", "plotly_white", "simple_white",
            "ggplot2", "seaborn", "presentation", "none",
        }
        theme = pick(params, "theme", "plotly_theme", "plotlyTheme", default="plotly_dark")
        if not isinstance(theme, str) or theme not in valid_themes:
            theme = "plotly_dark"
        # The live node forces paper_bgcolor/plot_bgcolor to rgba(0,0,0,0) so
        # the figure blends into the editor canvas, which paints its own dark
        # background behind it. A notebook has no such canvas: transparent
        # just lets the page show through, so on Jupyter's default white
        # background plotly_dark's near-white font (#f2f5fa) draws light-grey
        # axis labels on white — legible in the app, invisible once exported.
        #
        # Not overriding the backgrounds is the fix. Every template ships a
        # matching background/font pair (plotly_dark: #111111 + #f2f5fa; the
        # light ones: white + #2a3f5f), so the figure carries its own
        # contrast and reads correctly whether the notebook is in light or
        # dark mode — and it fixes tick labels, title, legend and gridlines
        # together, not just the axis titles. This is the export's one
        # deliberate visual divergence from the live node: transparency is
        # host-integration for the canvas, not part of the chart itself.
        layout_common = "autosize=True"

        def _apply_layout(title_literal: str) -> List[str]:
            kwargs = f"title={title_literal}, {layout_common}"
            if theme == "none":
                return [f"{STEM}_fig.update_layout({kwargs})"]
            return [f"{STEM}_fig.update_layout(template={_py(theme)}, {kwargs})"]

        PDF = f"{STEM}_plot_df"
        FIG = f"{STEM}_fig"

        if ntype == "bar_chart":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            lines += [
                f"{PDF} = {OUT}[[{_py(x)}, {_py(y)}]].dropna()",
                f"{FIG} = px.bar({PDF}, x={_py(x)}, y={_py(y)})",
            ]
            lines += _apply_layout(_py(f"{y} × {x}"))
            lines.append(f"{FIG}.show()")
        elif ntype == "line_chart":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            mode = pick(params, "mode", "line_mode", "lineMode", default="lines") or "lines"
            line_shape = pick(params, "line_shape", "lineShape", default="linear") or "linear"
            line_dash = pick(params, "line_dash", "lineDash", default="solid") or "solid"
            connect_gaps = bool(pick(params, "connect_gaps", "connectGaps", default=False))
            lines += [
                f"{PDF} = {OUT}[[{_py(x)}, {_py(y)}]].loc[{OUT}[{_py(x)}].notna()].copy()",
                f"{PDF} = {PDF}.sort_values(by={_py(x)}, kind='mergesort')",
                f"{FIG} = px.line({PDF}, x={_py(x)}, y={_py(y)})",
                f"{FIG}.update_traces(mode={_py(mode)}, line_shape={_py(line_shape)}, "
                f"connectgaps={_py(connect_gaps)}, line={{'dash': {_py(line_dash)}}})",
            ]
            lines += _apply_layout(_py(f"{y} × {x}"))
            lines.append(f"{FIG}.show()")
        elif ntype == "scatter_plot":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            color_col = pick(params, "color_column", "colorColumn")
            group_col = pick(params, "group_column", "groupColumn")
            text_col = pick(params, "text_column", "textColumn")
            marker_size = pick(params, "marker_size", "markerSize", default=12) or 12
            mode = pick(params, "mode", "scatter_mode", "scatterMode", default="markers") or "markers"
            cols = [x, y] + [c for c in (color_col, text_col, group_col) if c]
            lines.append(f"{PDF} = {OUT}[{_py(cols)}].dropna(subset=[{_py(x)}, {_py(y)}])")
            kwargs = f"x={_py(x)}, y={_py(y)}"
            if group_col:
                kwargs += f", color={_py(group_col)}"
            elif color_col:
                kwargs += f", color={_py(color_col)}"
            if text_col:
                kwargs += f", text={_py(text_col)}"
            lines.append(f"{FIG} = px.scatter({PDF}, {kwargs})")
            lines.append(f"{FIG}.update_traces(mode={_py(mode)}, marker={{'size': {_py(marker_size)}}})")
            lines += _apply_layout(_py(f"{y} × {x}"))
            lines.append(f"{FIG}.show()")
        elif ntype == "pie_chart":
            labels_col = pick(
                params, "labels_column", "labelsColumn", "x_column", "xColumn", default=None
            )
            values_col = pick(
                params, "values_column", "valuesColumn", "y_column", "yColumn", default=None
            )
            hole = pick(params, "hole", "donut_hole", "donutHole", default=0) or 0
            textinfo = pick(params, "textinfo", "text_info", "textInfo", default="label+percent")
            lines += [
                f"{PDF} = {OUT}[[{_py(labels_col)}, {_py(values_col)}]].dropna()",
                f"{PDF}[{_py(values_col)}] = pd.to_numeric({PDF}[{_py(values_col)}], errors='coerce')",
                f"{PDF} = {PDF}.loc[{PDF}[{_py(values_col)}].notna()]",
                f"{FIG} = px.pie({PDF}, names={_py(labels_col)}, values={_py(values_col)}, "
                f"title={_py(f'{values_col} by {labels_col}')})",
                f"{FIG}.update_traces(hole={_py(float(hole))}, textinfo={_py(textinfo)})",
            ]
            if theme != "none":
                lines.append(f"{FIG}.update_layout(template={_py(theme)}, {layout_common})")
            else:
                lines.append(f"{FIG}.update_layout({layout_common})")
            lines.append(f"{FIG}.show()")
        elif ntype == "heatmap":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            z = pick(params, "z_column", "zColumn", "values_column", "valuesColumn")
            colorscale = pick(params, "colorscale", "color_scale", "colorScale", default="Hot") or "Hot"
            aggfunc = pick(params, "aggfunc", "agg_func", "aggFunc", "aggregation", default="mean") or "mean"
            WORK = f"{STEM}_work"
            PIVOT = f"{STEM}_pivot"
            lines += [
                f"{WORK} = {OUT}[[{_py(x)}, {_py(y)}, {_py(z)}]].dropna(subset=[{_py(x)}, {_py(y)}])",
                f"{WORK}[{_py(z)}] = pd.to_numeric({WORK}[{_py(z)}], errors='coerce')",
                f"{PIVOT} = pd.pivot_table({WORK}, index={_py(y)}, columns={_py(x)}, values={_py(z)}, "
                f"aggfunc={_py(aggfunc)}, dropna=False)",
                f"{FIG} = go.Figure(data=go.Heatmap("
                f"z={PIVOT}.to_numpy(dtype=float), "
                f"x=[str(c) for c in {PIVOT}.columns.tolist()], "
                f"y=[str(i) for i in {PIVOT}.index.tolist()], "
                f"colorscale={_py(colorscale)}))",
            ]
            lines += _apply_layout(_py(f"{z} by {y} × {x}"))
            lines.append(f"{FIG}.update_xaxes(side='top')")
            lines.append(f"{FIG}.show()")
        elif ntype == "time_series":
            date_col = pick(params, "date_column", "dateColumn", "x_column", "xColumn")
            y_cols = pick(params, "y_columns", "yColumns")
            if not y_cols:
                single = pick(params, "y_column", "yColumn")
                y_cols = [single] if single else []
            if isinstance(y_cols, str):
                y_cols = [c.strip() for c in y_cols.split(",") if c.strip()]
            mode = pick(params, "mode", "line_mode", "lineMode", default="lines") or "lines"
            connect_gaps = bool(pick(params, "connect_gaps", "connectGaps", default=False))
            line_y = y_cols[0] if len(y_cols) == 1 else list(y_cols)
            lines += [
                f"{PDF} = {OUT}[[{_py(date_col)}, *{_py(list(y_cols))}]].copy()",
                f"{PDF}[{_py(date_col)}] = pd.to_datetime({PDF}[{_py(date_col)}], errors='coerce')",
                f"{PDF} = {PDF}.loc[{PDF}[{_py(date_col)}].notna()].sort_values(by={_py(date_col)}, kind='mergesort')",
                f"{FIG} = px.line({PDF}, x={_py(date_col)}, y={_py(line_y)})",
                f"{FIG}.update_traces(mode={_py(mode)}, connectgaps={_py(connect_gaps)})",
            ]
            title = f"{y_cols[0]} over {date_col}" if len(y_cols) == 1 else f"{len(y_cols)} series over {date_col}"
            lines += _apply_layout(_py(title))
            lines.append(f"{FIG}.show()")
        elif ntype == "box_plot":
            y_cols = pick(params, "y_columns", "yColumns", "values_columns", "valuesColumns")
            if not y_cols:
                single = pick(params, "y_column", "yColumn", "values_column", "valuesColumn")
                y_cols = [single] if single else []
            if isinstance(y_cols, str):
                y_cols = [c.strip() for c in y_cols.split(",") if c.strip()]
            category_col = pick(params, "x_column", "xColumn", "category_column", "categoryColumn")
            group_col = pick(params, "group_column", "groupColumn")
            id_cols = [c for c in (category_col, group_col) if c]
            MELTED = f"{STEM}_melted"
            lines.append(f"{PDF} = {OUT}[[*{_py(id_cols)}, *{_py(list(y_cols))}]].copy()")
            if len(y_cols) == 1:
                if category_col and group_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py(y_cols[0])}, color={_py(group_col)}"
                elif category_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py(y_cols[0])}"
                elif group_col:
                    box_kwargs = f"x={_py(group_col)}, y={_py(y_cols[0])}"
                else:
                    box_kwargs = f"y={_py(y_cols[0])}"
                lines.append(f"{FIG} = px.box({PDF}, {box_kwargs})")
            else:
                lines.append(
                    f"{MELTED} = {PDF}.melt(id_vars={_py(id_cols)}, value_vars={_py(list(y_cols))}, "
                    "var_name='_series', value_name='_value')"
                )
                if category_col and group_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py('_value')}, color={_py(group_col)}, facet_col={_py('_series')}"
                elif category_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py('_value')}, color={_py('_series')}"
                elif group_col:
                    box_kwargs = f"x={_py('_series')}, y={_py('_value')}, color={_py(group_col)}"
                else:
                    box_kwargs = f"x={_py('_series')}, y={_py('_value')}"
                lines.append(f"{FIG} = px.box({MELTED}, {box_kwargs})")
            series_label = y_cols[0] if len(y_cols) == 1 else f"{len(y_cols)} series"
            title = f"Distribution of {series_label}"
            lines += _apply_layout(_py(title))
            lines.append(f"{FIG}.show()")
        else:  # treemap
            labels_col = pick(params, "labels_column", "labelsColumn")
            parents_col = pick(params, "parents_column", "parentsColumn")
            values_col = pick(params, "values_column", "valuesColumn")
            textinfo = pick(params, "textinfo", "text_info", "textInfo", default="label+value")
            lines.append(f"{PDF} = {OUT}.copy()")
            treemap_kwargs = (
                f"labels={PDF}[{_py(labels_col)}].astype(str).tolist(), "
                f"parents={PDF}[{_py(parents_col)}].astype(str).tolist(), "
                f"textinfo={_py(textinfo)}"
            )
            if values_col:
                treemap_kwargs += f", values=pd.to_numeric({PDF}[{_py(values_col)}], errors='coerce').tolist()"
            lines.append(f"{FIG} = go.Figure(go.Treemap({treemap_kwargs}))")
            title = f"{labels_col} → {parents_col} · {values_col}" if values_col else f"{labels_col} → {parents_col}"
            lines += _apply_layout(_py(title))
            lines.append(f"{FIG}.show()")
    elif ntype == "feature_select":
        # run_feature_schema (embedded helper block) mirrors
        # execute_feature_schema: same validation, and the same two
        # data-dependent results the old placeholder couldn't produce —
        # task_type inferred from the target's values when set to "auto", and
        # selected_features derived from the frame when no explicit list was
        # picked. Emitting the raw feature_columns field instead was actively
        # wrong for the common case: an empty list there means "use every
        # column except target/passthrough/ignored", not "no features".
        schema_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        # ir.py resolves the ancestor ml_config at export time — the live node
        # finds it by walking parent NodeItems.
        upstream_target = params.get("_upstream_target") or None
        upstream_task = params.get("_upstream_task_type") or None
        lines += [
            f"{STEM}_schema_form_data = {_py(schema_params)}",
            f"{STEM}_ml_config = run_feature_schema(",
            f"    {IN}, {STEM}_schema_form_data,",
            f"    upstream_target={_py(upstream_target)},",
            f"    upstream_task_type={_py(upstream_task)},",
            ")",
            # The node reuses its parent's parquet unchanged, so this is a
            # reference, not a copy.
            f"{OUT} = {IN}  # schema node: validates and describes, no row transform",
            f"print('target:', {STEM}_ml_config['target_column'], "
            f"'| task:', {STEM}_ml_config['task_type'], "
            f"'| features:', {STEM}_ml_config['n_selected'], 'of', {STEM}_ml_config['n_candidates'])",
        ]
    elif ntype == "split_data":
        simple = _simple_split_data_spec(params)
        if simple is not None:
            # No stratification configured — reduces to a plain
            # train_test_split() call with test_size/train_size resolved
            # the same way split_data.py does, without run_split_data's helper.
            lines += [
                f"{STEM}_train_df, {STEM}_test_df = train_test_split({IN}, **{_py(simple)})",
                f"{OUT} = {STEM}_train_df",
            ]
        else:
            # run_split_data (embedded helper block) mirrors execute_split_data:
            # accepts test_size as a fraction, percent, or integer sample count,
            # supports train_size as an alternative, and applies stratification.
            split_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
            lines += [
                f"{STEM}_split_form_data = {_py(split_params)}",
                f"{STEM}_train_df, {STEM}_test_df = run_split_data({IN}, {STEM}_split_form_data)",
                f"{OUT} = {STEM}_train_df",
            ]
    elif ntype == "clustering":
        # run_clustering (embedded helper block) mirrors execute_clustering:
        # same algorithm normalization and validation, same feature-column
        # resolution, same scaling, the same sklearn estimator built from the
        # same params, and the same quality metrics.
        cluster_params = _clustering_form_data(params)
        # The live node finds its feature list by walking parents for an
        # ml_config (a Preprocess/Feature-select node upstream). That needs
        # NodeItem rows, so ir.py resolves it at export time into
        # _upstream_features and it's baked in here.
        upstream = params.get("_upstream_features") or None
        lines += [
            f"{STEM}_clustering_form_data = {_py(cluster_params)}",
            f"{STEM}_upstream_features = {_py(upstream)}",
            f"{OUT}, {STEM}_cluster_config, {STEM}_cluster_metrics = run_clustering(",
            f"    {IN}, {STEM}_clustering_form_data, upstream_features={STEM}_upstream_features,",
            ")",
            f"print('clusters:', {STEM}_cluster_metrics['n_clusters'], "
            f"'| sizes:', {STEM}_cluster_metrics['cluster_sizes'], "
            f"'| silhouette:', {STEM}_cluster_metrics['silhouette_score'])",
        ]
    elif ntype == "preprocess":
        # run_fit_preprocess (embedded helper block) mirrors
        # execute_fit_preprocess: the same ColumnTransformer built from the same
        # per-column encoder map, the same VarianceThreshold, the same optional
        # univariate selection, the same target encoding and column mapping.
        pre_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        lines += [
            f"{STEM}_preprocess_form_data = {_py(pre_params)}",
            f"{OUT}, {STEM}_preprocessor = run_fit_preprocess(",
            f"    {IN}, {STEM}_preprocess_form_data, {_ml_config_expr(params, var_names or {})},",
            ")",
            # The artifact carries the ml_config forward with selected_features
            # replaced by the encoded output columns — that's what a downstream
            # Train step reads.
            f"{STEM}_ml_config = {STEM}_preprocessor['ml_config']",
            f"print('encoded features:', {STEM}_preprocessor['config']['n_output_features'], "
            f"'| rows:', {STEM}_preprocessor['config']['n_rows'], "
            f"'| task:', {STEM}_preprocessor['config']['task_type'])",
        ]
    elif ntype == "train":
        # run_train (embedded helper block) mirrors execute_train: the same
        # target/feature resolution, the same null handling in _prepare_xy, the
        # same hyperparameters, the same LGBMClassifier/LGBMRegressor.
        # preprocessor_file_id points at the Wagtail Document holding the fitted
        # preprocessor. run_train never reads it — it only fed the train_config
        # metadata the export drops — and in a script the preprocessor is a
        # variable, so emitting a database id would just be a dead number.
        train_params = {
            k: v for k, v in params.items()
            if not str(k).startswith("_")
            and k not in ("preprocessor_file_id", "preprocessorFileId")
        }
        # Early stopping evaluates on the split node's holdout, never fits on
        # it. ir.py only records _valid_html_id when the live node would have
        # found that holdout (an immediate split_data parent with a complete
        # split_config), so the export uses one exactly when the node does.
        valid_hid = pick(params, "_valid_html_id")
        valid_var = (var_names or {}).get(valid_hid) if valid_hid else None
        valid_expr = f"{_stem_of(valid_var)}_test_df" if valid_var else "None"
        lines += [
            f"{STEM}_train_form_data = {_py(train_params)}",
            f"{STEM}_model, {STEM}_train_config, {STEM}_training_metrics = run_train(",
            f"    {IN}, {STEM}_train_form_data, {_ml_config_expr(params, var_names or {})},",
            f"    valid_df={valid_expr},",
            ")",
            # A model isn't a dataframe; the frame passes through so downstream
            # nodes still have data, and {STEM}_model carries the estimator.
            f"{OUT} = {IN}",
            f"print('trained:', {STEM}_train_config['task_type'], "
            f"'| features:', len({STEM}_train_config['feature_names']), "
            f"'| best_iteration:', {STEM}_training_metrics['best_iteration'])",
        ]
    elif ntype == "feature_rank" and model_stem:
        # run_feature_rank (embedded helper block) mirrors
        # execute_feature_rank. The live node loads a booster out of a Wagtail
        # Document; here the Train step's fitted estimator is already in scope,
        # and .booster_ is the same object _load_booster reconstructed from
        # that document's text.
        # The model_* fields name which node holds the model; that's already
        # resolved into the booster argument, so emitting a NodeItem primary key
        # or html_id would just be a dead reference to the database. `theme`
        # only styled the bar chart, which the export doesn't reproduce.
        rank_params = {
            k: v for k, v in params.items()
            if not str(k).startswith("_")
            and k not in (
                "model_node_item_id", "modelNodeItemId",
                "train_node_item_id", "trainNodeItemId",
                "model_source_html_id", "modelSourceHtmlId",
                "theme", "plotly_theme", "plotlyTheme",
            )
        }
        lines += [
            f"{STEM}_rank_form_data = {_py(rank_params)}",
            f"{STEM}_feature_importance, {STEM}_rank_config = run_feature_rank(",
            f"    {model_stem}_model.booster_, {STEM}_rank_form_data,"
            f" {model_stem}_train_config,",
            ")",
            # Importances describe the model, not the rows: the frame passes
            # through and the ranking lands in its own dataframe.
            f"{OUT} = {IN}",
            f"{STEM}_importance_df = pd.DataFrame({STEM}_feature_importance)",
            f"print('feature importance by', {STEM}_rank_config['importance_type'], "
            f"'-', {STEM}_rank_config['n_features_shown'], 'of', "
            f"{STEM}_rank_config['n_features'], 'features')",
            f"print({STEM}_importance_df.head(10).to_string(index=False))",
        ]
    elif ntype == "evaluation" and model_stem and prep_stem and holdout_stem:
        # run_evaluation (embedded helper block) mirrors _prepare_test_dataframe
        # + execute_evaluation. The live node hunts three Documents down through
        # the graph; here the Train estimator, the Preprocess artifact and the
        # Split Data holdout are all already in scope.
        eval_params = {
            k: v for k, v in params.items()
            if not str(k).startswith("_")
            and k not in ("model_node_item_id", "modelNodeItemId",
                          "model_source_html_id", "modelSourceHtmlId")
        }
        lines += [
            f"{STEM}_eval_form_data = {_py(eval_params)}",
            f"{STEM}_metrics, {STEM}_eval_config = run_evaluation(",
            # Raw holdout rows, transformed with the SAME fitted preprocessor —
            # transform only, never refit, exactly as the node does.
            f"    {holdout_stem}_test_df, {model_stem}_model.booster_,",
            f"    {STEM}_eval_form_data, {model_stem}_train_config,"
            f" {prep_stem}_preprocessor,",
            ")",
            # Metrics describe the model, not the rows: the frame passes through.
            f"{OUT} = {IN}",
            # predict.py accepts Evaluation as a model source (_MODEL_SOURCE_IDS),
            # and the live Evaluation node republishes model_file_id in its
            # response_data for exactly that. Re-expose the same references so a
            # downstream Predict wired to this node finds them.
            f"{STEM}_model = {model_stem}_model",
            f"{STEM}_train_config = {model_stem}_train_config",
            f"print('holdout metrics (' + str({STEM}_eval_config['n_samples']) + ' rows):')",
            f"for _k, _v in {STEM}_metrics.items():",
            "    print('   ', _k, '=', _v)",
        ]
    elif ntype == "predict" and model_stem and _predict_data_var(params, incoming, var_names, model_stem):
        # run_predict (embedded helper block) mirrors
        # _prepare_inference_dataframe + execute_predict. Whether the rows need
        # the preprocessor stays a runtime decision, as in the node: a frame
        # that already carries the model's feature columns is scored as-is.
        data_var = _predict_data_var(params, incoming, var_names, model_stem)
        predict_params = {
            k: v for k, v in params.items()
            if not str(k).startswith("_")
            and k not in (
                "model_node_item_id", "modelNodeItemId",
                "train_node_item_id", "trainNodeItemId",
                "model_source_html_id", "modelSourceHtmlId",
                "data_node_item_id", "dataNodeItemId",
                "data_source_html_id", "dataSourceHtmlId",
                "model_file_id", "modelFileId", "input_data",
            )
        }
        prep_expr = f"{prep_stem}_preprocessor" if prep_stem else "None"
        lines += [
            f"{STEM}_predict_form_data = {_py(predict_params)}",
            f"{OUT}, {STEM}_predict_config, {STEM}_predict_stats = run_predict(",
            f"    {data_var}, {model_stem}_model.booster_,",
            f"    {STEM}_predict_form_data, {model_stem}_train_config, {prep_expr},",
            ")",
            f"print('scored', {STEM}_predict_config['n_rows_scored'], 'rows ->',"
            f" {STEM}_predict_config['prediction_column'], '|', {STEM}_predict_stats)",
        ]
    elif ntype in {"predict", "evaluation", "feature_rank"}:
        if ntype == "feature_rank":
            reason = " — no Train node in this export to read the model from"
        elif ntype == "evaluation":
            missing = [
                label for label, stem in (
                    ("Train", model_stem), ("Preprocess", prep_stem),
                    ("Split Data", holdout_stem),
                ) if not stem
            ]
            reason = f" — no {' / '.join(missing)} node in this export to read from"
        elif ntype == "predict":
            missing = ["Train"] if not model_stem else []
            if not _predict_data_var(params, incoming, var_names, model_stem):
                missing.append("data source")
            reason = f" — no {' / '.join(missing)} node in this export to read from"
        else:
            reason = ""
        lines += [
            f"# {ntype}: exported as a placeholder{reason}"
            " — refine using your local sklearn/lightgbm setup",
            f"{OUT} = {IN}.copy()",
        ]
    elif ntype in SKIP_TYPES:
        return []
    else:
        lines.append(f"# Unsupported node type in readable export: {ntype}")
        lines.append(f"{OUT} = {IN}.copy() if hasattr({IN}, 'copy') else {IN}")

    return lines


#: Every node type emit_step actually produces real code for. Anything else
#: (e.g. a chat/utility node like "ai_assistant" that has no data effect)
#: has nothing worth exporting — emit_plan drops those entirely rather than
#: emitting a dead "# Unsupported node type" placeholder cell/line.
_KNOWN_TYPES = frozenset({
    "read_csv", "read_excel", "read_json", "read_sql", "write_sql", "get_api",
    "text_loader", "text_cleaner", "tokenizer", "text_embedding",
    "text_classification", "sentiment_analysis", "similarity_search", "ner",
    "save_document",
    "filter", "cleaning", "aggregation", "flatten", "inspect",
    "schema_editor", "merge", "fuzzy_join", "save_file", "python_code",
    "rest_api", "condition_router", "report", "send_mail",
    "bar_chart", "line_chart", "scatter_plot", "pie_chart",
    "heatmap", "time_series", "box_plot", "treemap",
    "feature_select", "split_data",
    "preprocess", "train", "predict", "evaluation", "feature_rank", "clustering",
})


def _compute_var_names(order: List[str], node_by_id: Dict[str, dict]) -> Dict[str, str]:
    """
    Assign each non-skipped node a unique dataframe variable name derived
    from its display name (e.g. "Orders" -> orders_df, a second "Read JSON"
    -> read_json_2_df), so multi-branch workflows don't collide on one
    shared generic "df" — which is also what made merge/fuzzy_join reference
    variables that were never actually assigned anywhere.
    """
    used: Dict[str, int] = {}
    var_names: Dict[str, str] = {}
    for nid in order:
        node = node_by_id.get(nid)
        if not node:
            continue
        ntype = normalize_type(node.get("type", ""))
        if ntype in SKIP_TYPES or ntype not in _KNOWN_TYPES:
            continue
        label = node.get("name") or nid or ntype
        stem = _slugify_identifier(label)
        count = used.get(stem, 0)
        used[stem] = count + 1
        unique_stem = stem if count == 0 else f"{stem}_{count + 1}"
        var_names[nid] = f"{unique_stem}_df"
    return var_names


#: Node types whose emitted lines assign a fitted artifact a downstream ML node
#: needs. These replace the Wagtail Documents the live nodes round-trip through:
#: train assigns `{stem}_model`, preprocess assigns `{stem}_preprocessor`, and
#: split_data assigns `{stem}_test_df` (the holdout evaluation scores on).
_MODEL_PRODUCING_TYPES = frozenset({"train"})
_PREPROCESSOR_PRODUCING_TYPES = frozenset({"preprocess"})
_HOLDOUT_PRODUCING_TYPES = frozenset({"split_data"})


def _compute_stems(
    order: List[str],
    node_by_id: Dict[str, dict],
    var_names: Dict[str, str],
    types: FrozenSet[str],
) -> Dict[str, str]:
    """html_id -> variable stem, for nodes of the given types."""
    stems: Dict[str, str] = {}
    for nid in order:
        if nid not in var_names:
            continue
        if normalize_type((node_by_id.get(nid) or {}).get("type", "")) in types:
            stems[nid] = _stem_of(var_names[nid])
    return stems


def _model_source_stem(
    params: dict,
    incoming: List[str],
    model_stems: Dict[str, str],
) -> Optional[str]:
    """
    The variable stem of the node supplying this node's model, or None.

    Mirrors how feature_rank.py / predict.py find their model: an explicit
    model_source_html_id / model_node_item_id (which ir.py resolves into
    _model_html_id), else a connected source node. Returning None means no
    node in THIS export assigns a model — an upstream Train may exist in the
    workflow but be excluded, or the source may be an evaluation node that is
    still a placeholder — and the caller must not emit a reference to a
    variable nothing assigns.

    Every input is scanned rather than just the first: predict takes two, and
    the model source is as likely to be the second connection as the first.
    """
    hid = pick(params, "_model_html_id")
    if hid and hid in model_stems:
        return model_stems[hid]
    for candidate in incoming or ():
        if candidate in model_stems:
            return model_stems[candidate]
    return None


def _predict_data_var(
    params: dict,
    incoming: Optional[List[str]],
    var_names: Optional[Dict[str, str]],
    model_stem: Optional[str],
) -> Optional[str]:
    """
    The dataframe variable holding predict's INFERENCE rows.

    predict has two inputs and they are not ordered, so the data source is
    whichever one isn't the model: prefer the node ir.py resolved via
    predict.py's own _resolve_upstream_node_ids (_data_html_id), otherwise take
    the first connection whose variable isn't the model node's.
    """
    var_names = var_names or {}
    hid = pick(params, "_data_html_id")
    if hid and hid in var_names:
        return var_names[hid]
    for candidate in incoming or ():
        var = var_names.get(candidate)
        if var and _stem_of(var) != model_stem:
            return var
    return None


def _stem_for(params: dict, key: str, stems: Dict[str, str]) -> Optional[str]:
    """
    Variable stem of the node ir.py recorded under `key`, or None.

    None means that node is not in THIS export — an ancestor Preprocess or
    Split Data may exist in the workflow but be excluded — and the caller must
    not emit a reference to a variable nothing assigns.
    """
    hid = pick(params, key)
    return stems.get(hid) if hid else None


def emit_plan(ir: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Walk execution order once; shared by .py and notebook builders."""
    graph = ir["graph"]
    incoming = ir["incoming"]
    parameters = ir.get("parameters") or {}
    node_by_id = {n["id"]: n for n in graph.get("nodes", [])}
    var_names = _compute_var_names(ir["order"], node_by_id)
    model_stems = _compute_stems(ir["order"], node_by_id, var_names, _MODEL_PRODUCING_TYPES)
    prep_stems = _compute_stems(
        ir["order"], node_by_id, var_names, _PREPROCESSOR_PRODUCING_TYPES,
    )
    holdout_stems = _compute_stems(
        ir["order"], node_by_id, var_names, _HOLDOUT_PRODUCING_TYPES,
    )
    plan: List[Dict[str, Any]] = []
    for nid in ir["order"]:
        node = node_by_id.get(nid)
        if not node:
            continue
        ntype = normalize_type(node.get("type", ""))
        parents = incoming.get(nid, [])
        in_var = var_names.get(parents[0]) if parents else None
        if ntype in SKIP_TYPES or ntype not in _KNOWN_TYPES:
            # Nothing to export for this node (a hidden system node like
            # ai_assistant, or any other type emit_step doesn't recognize) —
            # drop it from the plan entirely instead of a dead placeholder
            # cell, and let any downstream node see straight through to its
            # own upstream var instead of one that was never assigned.
            if in_var is not None:
                var_names[nid] = in_var
            continue
        out_var = var_names.get(nid, "df")
        step_params = parameters.get(nid, {})
        model_stem = _model_source_stem(step_params, parents, model_stems)
        prep_stem = _stem_for(step_params, "_preprocessor_html_id", prep_stems)
        holdout_stem = _stem_for(step_params, "_split_html_id", holdout_stems)
        if ntype == "evaluation" and model_stem and prep_stem and holdout_stem:
            # This evaluation step will re-expose {stem}_model, so a later
            # Predict wired to it resolves. Registered only when it really does
            # emit that line — order is topological, so predict is reached
            # after. Registering evaluation nodes upfront would hand predict a
            # variable an evaluation that fell back to a placeholder never
            # assigned.
            model_stems[nid] = _stem_of(out_var)
        lines = emit_step(
            node,
            params=step_params,
            incoming=parents,
            in_var=in_var,
            out_var=out_var,
            var_names=var_names,
            model_stem=model_stem,
            prep_stem=prep_stem,
            holdout_stem=holdout_stem,
        )
        if not lines:
            continue
        helper_key, helper_selector = _step_helper_key(
            ntype, step_params,
            model_stem=model_stem,
            prep_stem=prep_stem,
            holdout_stem=holdout_stem,
            data_var=_predict_data_var(step_params, parents, var_names, model_stem),
        )
        plan.append({
            "id": nid,
            "type": ntype,
            "name": node.get("name") or nid,
            "lines": lines,
            "out_var": out_var,
            "helper_key": helper_key,
            "helper_selector": helper_selector,
        })
    return plan
