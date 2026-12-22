"""
Per-node emitters that produce plain, readable Python (not a mini runtime).
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import pandas as pd

from node_editor.save_code.constants import CHART_TYPES, SKIP_TYPES, normalize_type
from node_editor.save_code.form_utils import pick, truthy
from node_editor.utils.data.aggregation import _TIME_FREQ as _AGG_TIME_FREQ
from node_editor.utils.data.aggregation import _is_pivot_mode as _agg_is_pivot_mode
from node_editor.utils.data.aggregation import _normalize_op as _agg_normalize_op
from node_editor.utils.data.cleaning import _coerce_bool as _cleaning_coerce_bool
from node_editor.utils.data.cleaning import _coerce_mapped_to as _cleaning_coerce_mapped_to
from node_editor.utils.data.cleaning import _column_name_list as _cleaning_column_name_list
from node_editor.utils.data.cleaning import _normalize_case_mode as _cleaning_normalize_case_mode
from node_editor.utils.data.cleaning import _split_mapping_from as _cleaning_split_mapping_from
from node_editor.utils.data.cleaning import _step_is_enabled as _cleaning_step_is_enabled
from node_editor.utils.data.cleaning import _validation_invalid_action as _cleaning_validation_invalid_action
from node_editor.utils.data.cleaning import _validation_rule_kind as _cleaning_validation_rule_kind
from node_editor.utils.data.cleaning import _validation_rules_list as _cleaning_validation_rules_list
from node_editor.utils.data.cleaning import _value_mapping_from_raw as _cleaning_value_mapping_from_raw
from node_editor.utils.data.cleaning import _value_mapping_to_raw as _cleaning_value_mapping_to_raw
from node_editor.utils.data.filter import _SUPPORTED_OPS as _FILTER_SUPPORTED_OPS
from node_editor.utils.miscellaneous.condition_router import (
    _AGGREGATES as _ROUTER_AGGREGATES,
    _SUPPORTED_OPS as _ROUTER_SUPPORTED_OPS,
    _try_parse_number as _router_try_parse_number,
    normalize_router_operator as _router_normalize_operator,
)
from node_editor.utils.machine_learning.feature_select import (
    _explicit_feature_columns as _fs_explicit_feature_columns,
    _id_column as _fs_id_column,
    _ignored_columns as _fs_ignored_columns,
    _normalize_task_type as _fs_normalize_task_type,
    _passthrough_columns as _fs_passthrough_columns,
)
from node_editor.utils.data.filter import normalize_filter_operator as _filter_normalize_operator
from node_editor.utils.data.filter import parse_filter_conditions
from node_editor.utils.data.read_sql import _parse_host
from node_editor.utils.data.schema_editor import SCHEMA_VERSION as _SCHEMA_VERSION
from node_editor.utils.data.schema_editor import _coerce_bool as _schema_coerce_bool
from node_editor.utils.data.schema_editor import _normalize_op as _schema_normalize_op
from node_editor.utils.data.schema_editor import _order_ops as _schema_order_ops
from node_editor.utils.data.schema_editor import _strict as _schema_strict
from node_editor.utils.data.schema_editor import resolve_compiled_ops as _resolve_schema_ops
from node_editor.utils.machine_learning.split_data import _normalize_test_size as _split_normalize_test_size
from node_editor.utils.machine_learning.split_data import _normalize_train_size as _split_normalize_train_size
from node_editor.utils.machine_learning.clustering import (
    _build_clusterer as _clustering_build_clusterer,
    _cluster_label_name as _clustering_label_name,
    _ignored_columns as _clustering_ignored_columns,
    _normalize_algorithm as _clustering_normalize_algorithm,
    _passthrough_columns as _clustering_passthrough_columns,
)
from node_editor.utils.machine_learning.evaluation import _normalize_average as _evaluation_normalize_average
from node_editor.utils.machine_learning.feature_rank import (
    _int_param as _rank_int_param,
    _resolve_ignore_zero as _rank_resolve_ignore_zero,
    _resolve_importance_type as _rank_resolve_importance_type,
)
from node_editor.utils.machine_learning.train import (
    _DEFAULT_HYPERPARAMS as _TRAIN_DEFAULTS,
    _hyperparameters as _train_hyperparameters,
    _int_param as _train_int_param,
    _normalize_task_type as _train_normalize_task_type,
)
from node_editor.utils.machine_learning.preprocess import (
    _normalize_encoder_name as _pp_normalize_encoder_name,
    _normalize_selection_method as _pp_normalize_selection_method,
)


def _py(value: Any) -> str:
    """Emit a Python literal; strings use double quotes for readable exports."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def _py_list(values: Any) -> str:
    """A list literal, each item through _py (so strings keep double quotes)."""
    return "[" + ", ".join(_py(v) for v in values) + "]"


def _py_dict(mapping: Any) -> str:
    """A dict literal, each key and value through _py."""
    return "{" + ", ".join(f"{_py(k)}: {_py(v)}" for k, v in mapping.items()) + "}"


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


def _filter_condition_mask(
    condition: dict, frame: str
) -> Optional[Tuple[Optional[str], Optional[str]]]:
    """
    (mask expression, embedded-helper group) for one filter condition.

    None means this condition isn't reducible and the whole node should fall
    back to apply_filter_pipeline. A (None, None) pair means the condition
    matches every row (the node's empty-needle case), so it contributes no
    expression at all.

    The three text operators are a single pandas call each, and so is an
    equals against an empty value — those come back with no helper group.
    equals/not_equals against a real value, and the ordered comparisons,
    choose their comparison from the column's dtype at RUNTIME (numeric,
    datetime, bool, text), which is not knowable here: those keep the node's
    own function, named as the group whose source has to travel with it.
    """
    column = condition.get("column")
    if not column:
        return None
    operator = _filter_normalize_operator(condition.get("operator"))
    if operator not in _FILTER_SUPPORTED_OPS:
        # The node raises for these; let it, with its own message.
        return None
    value = condition.get("value")
    series = f"{frame}[{_py(str(column))}]"

    if operator in ("greater_than_or_equal", "less_than_or_equal"):
        if value is None or str(value).strip() == "":
            # build_filter_mask requires a value here and says which column
            # is missing one — worth more than an inlined comparison.
            return None
        return f"_mask_numeric_compare({series}, {_py(value)}, {_py(operator)})", "ordered"

    if operator in ("equals", "not_equals"):
        if value is None:
            # _compare_values_for_equals's own first branch: no value means
            # "is this blank", and that needs no dtype knowledge.
            return (f"{series}.isna()" if operator == "equals" else f"{series}.notna()"), None
        call = f"_compare_values_for_equals({series}, {_py(value)})"
        return (call if operator == "equals" else f"~{call}"), "equals"

    needle = "" if value is None else str(value)
    if needle == "":
        # The node matches every row rather than nothing.
        return None, None
    text = f'{series}.astype("string").fillna("")'
    if operator == "contains":
        # re.escape at export time, exactly as the node escapes it — an
        # ordinary needle comes through unchanged.
        return (
            f"{text}.str.contains({_py(re.escape(needle))}, case=False, na=False, regex=True)",
            None,
        )
    if operator == "starts_with":
        return f"{text}.str.lower().str.startswith({_py(needle.lower())}, na=False)", None
    if operator == "ends_with":
        return f"{text}.str.lower().str.endswith({_py(needle.lower())}, na=False)", None
    return None


def _filter_masks(params: dict, frame: str) -> Optional[Tuple[List[str], FrozenSet[str]]]:
    """
    (one mask expression per condition that narrows anything, the helper
    groups those expressions call) — or None if any condition isn't
    reducible. An empty expression list means every condition matches every
    row.
    """
    expressions: List[str] = []
    groups: set = set()
    for condition in parse_filter_conditions(params):
        resolved = _filter_condition_mask(condition, frame)
        if resolved is None:
            return None
        expression, group = resolved
        if expression is None:
            continue
        expressions.append(expression)
        if group:
            groups.add(group)
    return expressions, frozenset(groups)


def _filter_inline_lines(
    params: dict, in_var: str, out_var: str, stem: str
) -> Optional[List[str]]:
    """
    The conditions as one plain pandas mask and a .loc[...], or None when a
    condition isn't reducible and the raw config has to go to the real
    apply_filter_pipeline.

    Everything apply_filter_pipeline/build_filter_mask do before reaching a
    comparison — read the pipeline, alias the operator, check it's supported,
    check an ordered comparison has a value, AND the masks together — is
    settled at export time, so only the comparisons themselves are worth
    carrying. An empty list (nothing configured) is a valid answer, and not
    the same as None.
    """
    if not parse_filter_conditions(params):
        return []
    resolved = _filter_masks(params, in_var)
    if resolved is None:
        return None
    expressions, _ = resolved
    if not expressions:
        # Every condition matches every row — still a copy, as .loc[] on an
        # all-true mask gives.
        return [f"{out_var} = {in_var}.copy()  # Every filter condition matches every row"]

    mask = f"{stem}_mask"
    lines = [f"{mask} = {expressions[0]}"]
    lines += [f"{mask} &= {expression}" for expression in expressions[1:]]
    lines.append(f"{out_var} = {in_var}.loc[{mask}].copy()")
    return lines


def _filter_helper_selector(params: dict) -> Optional[FrozenSet[str]]:
    """
    Which comparison groups this node's own emitted lines call — an empty
    set when every condition inlined, None when it falls back and needs the
    whole block.
    """
    resolved = _filter_masks(params, "df")
    if resolved is None:
        return None
    return resolved[1]


_ROUTER_ORDERED_OPS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


def _router_value_lines(
    column: str, aggregate: str, frame: str, prefix: str
) -> Tuple[List[str], str]:
    """
    (lines assigning {prefix}value, what is statically known about its type).

    resolve_column_value's aggregate decides that type outright: "any"/"all"
    hand back a bool, the four numeric ones a float, and only "first" leaves
    it to the column. Knowing which is what lets the comparison below shed
    most of its branches.
    """
    value = f"{prefix}value"
    cell = f"{frame}[{_py(column)}]"

    if aggregate == "first":
        return [f"{value} = {cell}.iloc[0]"], "unknown"

    if aggregate in ("any", "all"):
        flags = f"{prefix}flags"
        # _series_as_bool: "false" / "0" stay False, unlike Series.astype(bool).
        return [
            f"if pd.api.types.is_bool_dtype({cell}):",
            f"    {flags} = {cell}.fillna(False).astype(bool)",
            "else:",
            f'    {flags} = {cell}.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])',
            f"{value} = bool({flags}.{aggregate}())",
        ], "bool"

    numeric = f"{prefix}numeric"
    message = 'Column "%s" has no numeric values for %s.' % (column, aggregate)
    # Without this guard the aggregate of an all-null column is NaN and every
    # comparison quietly comes out False, where the node says why.
    return [
        f'{numeric} = pd.to_numeric({cell}, errors="coerce")',
        f"if {numeric}.notna().sum() == 0:",
        f"    raise ValueError({_py(message)})",
        f"{value} = float({numeric}.{aggregate}())",
    ], "float"


class _RouterComparison:
    """
    evaluate_condition for one known operator and one known right-hand value.

    Each method returns the expression for a branch the emitted code can still
    reach; the point of resolving the operator here is that every one of them
    collapses to a single comparison.
    """

    def __init__(self, op: str, right: Any):
        self.op = op
        self.right = right
        self.right_is_bool = isinstance(right, bool)
        self.right_number = None if self.right_is_bool else _router_try_parse_number(right)
        self.right_text = "" if right is None else str(right).strip()

    def numeric(self, left: str) -> str:
        """Both sides parsed as numbers."""
        if self.op == "eq":
            return f"bool(np.isclose({left}, {self.right_number!r}, equal_nan=False))"
        if self.op == "ne":
            return f"not bool(np.isclose({left}, {self.right_number!r}, equal_nan=False))"
        return f"{left} {_ROUTER_ORDERED_OPS[self.op]} {self.right_number!r}"

    def text(self, left: str) -> str:
        """Neither side is a number, so both are compared as trimmed strings."""
        operator = {"eq": "==", "ne": "!="}.get(self.op) or _ROUTER_ORDERED_OPS[self.op]
        return f"{left} {operator} {_py(self.right_text)}"

    def boolean(self, value: str, left: str = "bool") -> str:
        """
        _compare_booleans, for a left-hand side that is known to be a bool
        ("bool"), known not to be ("not_bool"), or unknown.

        Its "both" is _is_bool(left) and _is_bool(right), so whenever either
        side isn't a bool the comparison is a constant: eq and every ordered
        operator are False, ne is True. That is a quirk of the node — "any"
        against the STRING "true" is always False — and the export reproduces
        it rather than quietly fixing it.
        """
        if not self.right_is_bool or left == "not_bool":
            return "True" if self.op == "ne" else "False"

        literal = bool(self.right)
        both = None if left == "bool" else f"isinstance({value}, (bool, np.bool_))"

        def guard(expression: str) -> str:
            return expression if both is None else f"{both} and {expression}"

        if self.op in ("eq", "ne"):
            same = guard(f"bool({value}) == {literal!r}")
            return same if self.op == "eq" else f"not ({same})"
        return guard(f"bool({value}) {_ROUTER_ORDERED_OPS[self.op]} {literal!r}")


_ROUTER_LEFT_STATE = {"bool": "bool", "float": "not_bool", "unknown": "unknown"}


def _router_condition_lines(
    compare: "_RouterComparison", kind: str, value: str, met: str, prefix: str
) -> List[str]:
    if compare.right_is_bool:
        # evaluate_condition takes the bool branch when EITHER side is a bool,
        # so a boolean on the right settles it whatever the column holds.
        return [f"{met} = {compare.boolean(value, _ROUTER_LEFT_STATE[kind])}"]

    if kind == "bool":
        return [f"{met} = {compare.boolean(value)}"]

    if kind == "float":
        # The aggregate already produced a non-null float, so it is never a
        # bool and always parses — only one of the three branches survives.
        if compare.right_number is None:
            return [f"{met} = {compare.text(f'str({value}).strip()')}"]
        return [f"{met} = {compare.numeric(value)}"]

    # "first": the cell could be anything, so the full chain stays.
    number, text = f"{prefix}number", f"{prefix}text"
    lines = [
        f"if isinstance({value}, (bool, np.bool_)):",
        f"    {met} = {compare.boolean(value)}",
        "else:",
    ]
    if compare.right_number is None:
        # The configured value isn't a number, so the numeric branch of
        # evaluate_condition can never be taken however the cell parses.
        lines += [
            f'    {text} = "" if {value} is None else str({value}).strip()',
            f"    {met} = {compare.text(text)}",
        ]
        return lines
    lines += [
        "    try:",
        f"        {number} = float({value})",
        "    except (TypeError, ValueError):",
        f"        {number} = None",
        f"    if {number} is not None and np.isnan({number}):",
        f"        {number} = None",
        f"    if {number} is not None:",
        f"        {met} = {compare.numeric(number)}",
        "    else:",
        f'        {text} = "" if {value} is None else str({value}).strip()',
        f"        {met} = {compare.text(text)}",
    ]
    return lines


def _condition_router_plan(
    params: dict, in_var: str, out_var: str, stem: str
) -> Optional[List[str]]:
    """
    The routing decision, written out — or None when the node would raise (no
    column, an aggregate or operator it doesn't accept) and the raw config
    should go to the real resolve_column_value / evaluate_condition.

    Everything those two read from the form — the column, the aggregate, the
    operator, the value compared against — is settled here, and the aggregate
    settles the left-hand value's type as well. What is left is what depends
    on the data: the aggregate itself and, for "first", whether the cell
    parses as a number.
    """
    column = pick(params, "column", "filter_column", "filterColumn")
    if not column or not str(column).strip():
        # "Pick a table column to evaluate the condition." — the node's error.
        return None
    column = str(column).strip()

    aggregate = str(
        pick(params, "aggregate", "agg", default="first") or "first"
    ).strip().lower()
    if aggregate not in _ROUTER_AGGREGATES:
        return None

    operator = _router_normalize_operator(
        pick(params, "operator", "filter_operator", "filterOperator", default=">=")
    )
    if operator not in _ROUTER_SUPPORTED_OPS:
        return None
    right = pick(
        params, "threshold", "value", "filter_value", "filterValue",
        "right_value", "rightValue",
    )

    prefix = f"{stem}_"
    value, met = f"{prefix}value", f"{prefix}condition_met"

    lines = [
        f"{out_var} = {in_var}",
        "# NOTE: branching can't be reproduced in a linear script export —",
        "# both downstream paths run unconditionally below; this only reports",
        "# which branch the live workflow would take.",
    ]
    value_lines, kind = _router_value_lines(column, aggregate, out_var, prefix)
    lines += value_lines

    if operator == "contains":
        if right is None:
            lines.append(f"{met} = False  # no value configured to look for")
        else:
            lines.append(
                f"{met} = {value} is not None and "
                f"{_py(str(right).lower())} in str({value}).lower()"
            )
    else:
        lines += _router_condition_lines(
            _RouterComparison(operator, right), kind, value, met, prefix
        )

    lines.append(
        f"print('condition_router ->', 'true' if {met} else 'false', "
        f"'branch (value =', {value}, ')')"
    )
    return lines


def _evaluation_resolve_threshold(params: dict) -> Optional[float]:
    """
    _resolve_classification_threshold, which is a form field and nothing else.
    None when it isn't a number — the node raises for that.
    """
    explicit = pick(
        params,
        "classification_threshold", "classificationThreshold",
        "decision_threshold", "decisionThreshold", "threshold",
    )
    if explicit is None:
        return 0.5
    try:
        return float(explicit)
    except (TypeError, ValueError):
        return None


def _evaluation_transform_lines(
    p: str, holdout: str, prep: str, task_type: str
) -> List[str]:
    """
    The holdout, put through the SAME fitted preprocessor, and its target
    encoded the way Preprocess encoded the training target. Transform only —
    never refit — which is the whole reason the fitted objects are in scope.
    """
    target, encoded, test = f"{p}target", f"{p}encoded", f"{p}test_df"
    encoder, values = f"{p}target_encoder", f"{p}target_values"
    lines = [
        f"{encoded} = {prep}[\"pipeline\"].transform(",
        f"    {holdout}[[str(c) for c in {prep}[\"feature_columns\"]]]",
        ")",
        f"if {prep}.get(\"feature_selector\") is not None:",
        f"    {encoded} = {prep}[\"feature_selector\"].transform({encoded})",
        f"{test} = pd.DataFrame(",
        f"    {encoded}, columns={prep}[\"output_feature_names\"], index={holdout}.index,",
        ")",
        "",
        f"{encoder} = {prep}.get(\"target_encoder\")",
        f"if {encoder} is not None:",
        f"    {values} = {encoder}.transform({holdout}[{target}].astype(str))",
    ]
    if task_type == "regression":
        lines += [
            "else:",
            f'    {values} = pd.to_numeric({holdout}[{target}], errors="coerce").to_numpy(dtype=float)',
            f"    if np.isnan({values}).any():",
            '        raise ValueError("Regression target must be numeric.")',
        ]
    else:
        lines += [
            "else:",
            f"    if not pd.api.types.is_numeric_dtype({holdout}[{target}]):",
            '        raise ValueError("Classification target must be numeric in test data '
            'after Preprocess transform.")',
            f"    {values} = {holdout}[{target}].to_numpy()",
        ]
    lines.append(f"{test}[{target}] = {values}")
    return lines


def _evaluation_xy_lines(p: str, task_type: str) -> List[str]:
    """_prepare_xy: drop rows with a null target or any null feature."""
    target, test = f"{p}target", f"{p}test_df"
    names, work = f"{p}feature_names", f"{p}work"
    lines = [
        f"{p}usable = {test}[{target}].notna() & {test}[{names}].notna().all(axis=1)",
        f"{work} = {test}.loc[{p}usable]",
        f"if {work}.empty:",
        '    raise ValueError("No rows remain after dropping nulls in target and features.")',
        f"{p}X = {work}[{names}]",
    ]
    if task_type == "classification":
        lines += [
            f"if not pd.api.types.is_numeric_dtype({work}[{target}]):",
            '    raise ValueError("Classification target must be numeric after '
            'Preprocess transform.")',
            f"{p}y_true = {work}[{target}].to_numpy()",
        ]
    else:
        lines += [
            f'{p}y_true = pd.to_numeric({work}[{target}], errors="coerce").to_numpy(dtype=float)',
            f"if np.isnan({p}y_true).any():",
            '    raise ValueError("Regression target must be numeric.")',
        ]
    return lines


def _evaluation_classification_lines(p: str, booster: str, average: str, threshold: float) -> List[str]:
    """
    Scoring and the metrics themselves. classification_predict stays a named
    call: turning LightGBM's raw output into labels and per-class
    probabilities is a real algorithm, not a setting.
    """
    labels, display = f"{p}class_labels", f"{p}display_labels"
    proba, score = f"{p}y_proba", f"{p}y_score"
    return [
        f"{p}y_pred, {proba} = classification_predict(",
        f"    {booster}, {p}X, classification_threshold={threshold!r},",
        ")",
        f"{p}n_model_classes = booster_num_classes({booster})",
        f"if {proba} is not None:",
        f"    {proba} = normalize_classification_proba(",
        f"        {proba}, len({p}X), {p}n_model_classes,",
        "    )",
        "",
        # _resolve_evaluation_class_labels: the encoder's classes when there is
        # one, otherwise the model's own class count.
        f"{p}label_classes = ("
        f"[str(c) for c in getattr({p}target_encoder, \"classes_\", [])]",
        f"    if {p}target_encoder is not None else []",
        ")",
        f"if {p}label_classes:",
        f"    if {p}n_model_classes > 2 and len({p}label_classes) != {p}n_model_classes:",
        "        raise ValueError(",
        f'            f"Target encoder defines {{len({p}label_classes)}} classes but the "',
        f'            f"model expects {{{p}n_model_classes}}."',
        "        )",
        f"    {labels} = list(range(len({p}label_classes)))",
        f"    {display} = {p}label_classes",
        f"elif {p}n_model_classes > 2:",
        f"    {labels} = list(range({p}n_model_classes))",
        f"    {display} = [str(i) for i in {labels}]",
        "else:",
        f"    {labels}, {display} = [0, 1], [\"0\", \"1\"]",
        "",
        f"{score} = (",
        f"    binary_positive_scores({proba}, len({p}X))",
        f"    if len({labels}) == 2 and {proba} is not None else None",
        ")",
        f"{p}metrics = {{",
        f'    "accuracy": float(accuracy_score({p}y_true, {p}y_pred)),',
        f'    "precision": float(precision_score('
        f"{p}y_true, {p}y_pred, average={_py(average)}, zero_division=0)),",
        f'    "recall": float(recall_score('
        f"{p}y_true, {p}y_pred, average={_py(average)}, zero_division=0)),",
        f'    "f1": float(f1_score('
        f"{p}y_true, {p}y_pred, average={_py(average)}, zero_division=0)),",
        f'    "n_samples": len({p}y_true),',
        f'    "n_classes": len({labels}),',
        f'    "confusion_matrix": confusion_matrix('
        f"{p}y_true, {p}y_pred, labels={labels}).tolist(),",
        f'    "confusion_matrix_labels": list({display}),',
        "}",
        f"if len(np.unique({p}y_true)) >= 2:",
        f"    if {score} is not None and len({labels}) == 2:",
        f'        {p}metrics["roc_auc"] = float(roc_auc_score({p}y_true, {score}))',
        f'        {p}metrics["pr_auc"] = float(average_precision_score({p}y_true, {score}))',
        f"    elif {proba} is not None and len({labels}) > 2:",
        f'        {p}metrics["roc_auc_ovr"] = float(roc_auc_score(',
        f'            {p}y_true, {proba}, multi_class="ovr", average={_py(average)},',
        "        ))",
    ]


def _evaluation_regression_lines(p: str, booster: str) -> List[str]:
    return [
        f"{p}y_pred = {booster}.predict({p}X)",
        f"{p}mse = mean_squared_error({p}y_true, {p}y_pred)",
        f"{p}metrics = {{",
        f'    "mae": float(mean_absolute_error({p}y_true, {p}y_pred)),',
        f'    "mse": float({p}mse),',
        f'    "rmse": float(np.sqrt({p}mse)),',
        f'    "r2": float(r2_score({p}y_true, {p}y_pred)),',
        f'    "n_samples": int(len({p}y_true)),',
        "}",
    ]


def _evaluation_plan(
    params: dict,
    in_var: str,
    out_var: str,
    stem: str,
    *,
    task_type: Optional[str],
    model_stem: str,
    prep_stem: str,
    holdout_stem: str,
) -> Optional[List[str]]:
    """
    The holdout scoring this node performed, written out — or None when the
    task type isn't settled by the Train node's form and both halves of the
    comparison would have to travel.

    The averaging mode and the decision threshold are form fields and are
    baked in. What stays is what the data decides: transforming the holdout
    with the fitted preprocessor, aligning it to the model's feature columns,
    and the metrics themselves.
    """
    if task_type not in ("classification", "regression"):
        return None

    average = _evaluation_normalize_average(pick(params, "average", default="weighted"))
    threshold = _evaluation_resolve_threshold(params)
    if threshold is None:
        return None

    p = f"{stem}_"
    booster = f"{model_stem}_model.booster_"
    train_config = f"{model_stem}_train_config"
    prep = f"{prep_stem}_preprocessor"
    holdout = f"{holdout_stem}_test_df"
    target, names = f"{p}target", f"{p}feature_names"

    lines = [
        # Metrics describe the model, not the rows: the frame passes through.
        f"{out_var} = {in_var}",
        f"{target} = {train_config}[\"target_column\"]",
        f"{names} = [",
        f"    str(c) for c in ({train_config}.get(\"feature_names\") or [])",
        f"    if str(c) != {target}",
        "]",
        f"if not {names}:",
        '    raise ValueError("train_config.feature_names is required. '
        'Run Train on preprocessed data first.")',
        "",
    ]
    lines += _evaluation_transform_lines(p, holdout, prep, task_type)
    lines += [""]
    lines += _evaluation_xy_lines(p, task_type)
    lines += [""]
    if task_type == "classification":
        lines += _evaluation_classification_lines(p, booster, average, threshold)
    else:
        lines += _evaluation_regression_lines(p, booster)
    lines += [
        # A non-finite metric (r2 on a constant target) is reported as None,
        # the way the node's response records it.
        f"{p}metrics = {{",
        f"    k: (None if isinstance(v, float) and not np.isfinite(v) else v)",
        f"    for k, v in {p}metrics.items()",
        "}",
        "",
        # A downstream Predict may be wired to this node rather than to Train.
        f"{p}model = {model_stem}_model",
        f"{p}train_config = {train_config}",
        f"print('holdout metrics (' + str(len({p}y_true)) + ' rows):')",
        f"for _k, _v in {p}metrics.items():",
        "    print('   ', _k, '=', _v)",
    ]
    return lines


# predict.py rounds probability columns to this many places.
_PREDICT_DECIMAL_PLACES = 4


def _predict_plan(
    params: dict,
    out_var: str,
    stem: str,
    *,
    task_type: Optional[str],
    model_stem: str,
    data_var: str,
    prep_expr: str,
) -> Optional[List[str]]:
    """
    The scoring this node performed, written out — or None when the task type
    isn't settled by the Train node's form.

    The decision threshold is a form field and is baked in. What stays is what
    the data decides: whether the rows already carry the model's feature
    columns or have to go through the fitted preprocessor first, and — for a
    classifier — turning the booster's raw output into labels and per-class
    probabilities, which keeps its named call.
    """
    if task_type not in ("classification", "regression"):
        return None
    threshold = _evaluation_resolve_threshold(params)
    if threshold is None:
        return None

    p = f"{stem}_"
    booster = f"{model_stem}_model.booster_"
    train_config = f"{model_stem}_train_config"
    names, prepared = f"{p}feature_names", f"{p}prepared"
    target, column = f"{p}target", f"{p}output_column"

    lines = [
        f"{names} = [str(c) for c in ({train_config}.get(\"feature_names\") or [])]",
        f"if not {names}:",
        '    raise ValueError("train_config.feature_names is required. '
        'Run Train on preprocessed data first.")',
        "",
        # Rows that already carry the model's columns go straight in; anything
        # else goes through the SAME fitted preprocessor first.
        f"if all(c in {data_var}.columns for c in {names}):",
        f"    {prepared} = {data_var}",
        "else:",
        f"    {p}artifact = {prep_expr}",
        f"    {p}source_columns = [str(c) for c in ({p}artifact or {{}}).get(\"feature_columns\") or []]",
        f"    {p}absent = [c for c in {names} if c not in {data_var}.columns]",
        f"    if not {p}artifact or not {p}source_columns:",
        f'        raise ValueError(f"Model feature columns missing in input data: {{{p}absent}}")',
        f"    {p}missing = [c for c in {p}source_columns if c not in {data_var}.columns]",
        f"    if {p}missing:",
        "        raise ValueError(",
        f'            f"Columns missing for preprocessing inference data: {{{p}missing}}"',
        "        )",
        f"    {p}encoded = {p}artifact[\"pipeline\"].transform({data_var}[{p}source_columns])",
        f"    if {p}artifact.get(\"feature_selector\") is not None:",
        f"        {p}encoded = {p}artifact[\"feature_selector\"].transform({p}encoded)",
        f"    {prepared} = pd.DataFrame(",
        f"        {p}encoded, columns={p}artifact[\"output_feature_names\"], index={data_var}.index,",
        "    )",
        f"    for {p}column in ({p}artifact.get(\"passthrough_columns\") or []):",
        f"        if {p}column in {data_var}.columns and {p}column not in {prepared}.columns:",
        f"            {prepared}[{p}column] = {data_var}[{p}column].values",
        "",
        f"{p}absent = [c for c in {names} if c not in {prepared}.columns]",
        f"if {p}absent:",
        f'    raise ValueError(f"Model feature columns missing in input data: {{{p}absent}}")',
        f"{p}X = {prepared}[{names}].copy()",
        "",
    ]

    if task_type == "classification":
        lines += [
            f"{p}prediction, {p}proba = classification_predict(",
            f"    {booster}, {p}X, classification_threshold={threshold!r},",
            ")",
            # _decode_class_predictions: back to the labels Preprocess encoded.
            f"{p}encoder = ({prep_expr} or {{}}).get(\"target_encoder\")",
            f"{p}classes = ("
            f"[str(c) for c in getattr({p}encoder, \"classes_\", [])]",
            f"    if {p}encoder is not None else []",
            ")",
            f"{p}index = np.asarray({p}prediction)",
            f'{p}index = (np.rint({p}index).astype(int) if {p}index.dtype.kind == "f"',
            f"           else {p}index.astype(int))",
            f"{p}decoded = {p}index",
            f"if {p}encoder is not None:",
            "    try:",
            f"        {p}decoded = {p}encoder.inverse_transform({p}index)",
            "    except (ValueError, IndexError):",
            f"        {p}decoded = {p}index",
            f"if {p}decoded is {p}index and {p}classes:",
            f"    {p}decoded = np.array([",
            f"        {p}classes[i] if 0 <= i < len({p}classes) else str(i) for i in {p}index",
            "    ])",
        ]
    else:
        lines += [
            f"{p}prediction, {p}proba = {booster}.predict({p}X), None",
            f"{p}decoded = {p}prediction",
        ]

    lines += [
        "",
        f"{target} = {train_config}.get(\"target_column\")",
        f'{column} = str({target} or "").strip() or "prediction"',
        f"{out_var} = {data_var}.copy()",
        f"{out_var}[{column}] = {p}decoded",
    ]
    if task_type == "classification":
        lines += [
            f"if {p}proba is not None:",
            f"    {p}rounded = np.round({p}proba, {_PREDICT_DECIMAL_PLACES})",
            f"    for {p}i in range({p}rounded.shape[1]):",
            f'        {out_var}["probability_class_" + str({p}i)] = {p}rounded[:, {p}i]',
            "",
            f"{p}counts = pd.Series({p}decoded).value_counts(dropna=False)",
            f"{p}stats = {{",
            '    "task_type": "classification",',
            f'    "count": int(len({p}decoded)),',
            f'    "class_distribution": {{str(k): int(v) for k, v in {p}counts.items()}},',
            "}",
        ]
    else:
        lines += [
            "",
            f'{p}values = pd.to_numeric(pd.Series({p}decoded), errors="coerce")',
            f"{p}stats = {{",
            '    "task_type": "regression",',
            f'    "count": int({p}values.notna().sum()),',
            f'    "min": float({p}values.min()) if {p}values.notna().any() else None,',
            f'    "max": float({p}values.max()) if {p}values.notna().any() else None,',
            f'    "mean": float({p}values.mean()) if {p}values.notna().any() else None,',
            "}",
        ]
    lines.append(
        f"print('scored', len({out_var}), 'row(s) into', {column}, '|', {p}stats)"
    )
    return lines


def _clustering_estimator_call(params: dict, algorithm: str) -> Optional[str]:
    """
    The estimator constructor, with only the arguments this node's form
    actually changes.

    Built by calling clustering.py's own _build_clusterer at export time — so
    every alias, default and range check is exactly the node's — and then
    reading back the parameters that differ from the class's own defaults.
    None when the node would refuse the configuration.
    """
    try:
        estimator = _clustering_build_clusterer(params, algorithm)
    except Exception:
        return None

    cls = type(estimator)
    try:
        defaults = cls().get_params()
        configured = estimator.get_params()
    except Exception:
        return None

    arguments = []
    for name in sorted(configured):
        value = configured[name]
        if not isinstance(value, (str, int, float, bool, type(None))):
            # An estimator-valued parameter is not something to write out.
            return None
        try:
            if repr(value) == repr(defaults.get(name)):
                continue
        except Exception:
            return None
        arguments.append(f"{name}={_py(value)}")
    return f"{cls.__name__}({', '.join(arguments)})"


def _clustering_plan(
    params: dict, in_var: str, out_var: str, stem: str
) -> Optional[List[str]]:
    """
    The clustering this node performed, written out — or None when the form
    asks for something the node refuses.

    The algorithm and all of its parameters are form fields, so the estimator
    is constructed with its actual arguments. What stays is what the data
    decides: which columns are numeric, the scaling, the fit, and the quality
    scores.
    """
    try:
        algorithm = _clustering_normalize_algorithm(pick(params, "algorithm", default="kmeans"))
        label_column = _clustering_label_name(params)
        passthrough = _clustering_passthrough_columns(params)
        ignored = _clustering_ignored_columns(params)
    except Exception:
        return None

    explicit = pick(params, "feature_columns", "featureColumns")
    if explicit is not None and not isinstance(explicit, list):
        # "feature_columns must be a list of column names." — the node's error.
        return None
    upstream = params.get("_upstream_features") or None
    scale = truthy(pick(params, "scale_features", "scaleFeatures", default=True), default=True)

    call = _clustering_estimator_call(params, algorithm)
    if call is None:
        return None

    p = f"{stem}_"
    features, matrix, labels = f"{p}features", f"{p}X", f"{p}labels"
    skip = sorted({*passthrough, *ignored})

    lines = [
        f"if {in_var}.empty:",
        '    raise ValueError("Cannot cluster an empty dataset.")',
        f"if {_py(label_column)} in {in_var}.columns:",
        "    raise ValueError(",
        f'        \'Output column "{label_column}" already exists. \'',
        "        \"Choose a different cluster_label_column.\"",
        "    )",
    ]
    # _numeric_feature_columns: an explicit list, else the upstream schema's,
    # else every numeric column that isn't set aside.
    if explicit:
        source = f"{_py_list([str(c) for c in explicit])}"
        lines.append(f"{features} = [c for c in {source} if c not in {_py_list(skip)}]")
    elif upstream:
        source = _py_list([str(c) for c in upstream])
        lines.append(
            f"{features} = [c for c in {source} "
            f"if c in {in_var}.columns and c not in {_py_list(skip)}]"
        )
    else:
        lines += [
            f"{features} = [",
            f"    str(c) for c in {in_var}.columns",
            f"    if str(c) not in {_py_list(skip)} "
            f"and pd.api.types.is_numeric_dtype({in_var}[c])",
            "]",
        ]
    lines += [
        f"{p}absent = [c for c in {features} if c not in {in_var}.columns]",
        f"if {p}absent:",
        f'    raise ValueError(f\'Feature column not found: "{{{p}absent[0]}}"\')',
        f"{p}non_numeric = [",
        f"    c for c in {features} if not pd.api.types.is_numeric_dtype({in_var}[c])",
        "]",
        f"if {p}non_numeric:",
        "    raise ValueError(",
        f'        f\'Feature column "{{{p}non_numeric[0]}}" is not numeric. \'',
        '        "Use Preprocess upstream or choose numeric columns only."',
        "    )",
        f"if not {features}:",
        "    raise ValueError(",
        '        "No numeric feature columns found. '
        'Set feature_columns or connect Preprocess upstream."',
        "    )",
        f"if len({in_var}) < 2:",
        '    raise ValueError("Need at least 2 rows for clustering.")',
        "",
        f"for {p}column in {features}:",
        f"    if {in_var}[{p}column].isna().any():",
        "        raise ValueError(",
        f'            f\'Feature column "{{{p}column}}" contains missing values. \'',
        '            "Handle missing values upstream with the Cleaning node."',
        "        )",
        f"{matrix} = {in_var}[{features}].to_numpy(dtype=float)",
        f"if not np.isfinite({matrix}).all():",
        "    raise ValueError(",
        '        "Feature matrix contains non-finite values (inf). "',
        '        "Handle data quality upstream with the Cleaning node."',
        "    )",
    ]
    if scale:
        lines += [
            f"{p}scaler = StandardScaler()",
            f"{matrix} = {p}scaler.fit_transform({matrix})",
        ]
    else:
        lines.append(f"{p}scaler = None")

    lines += [
        "",
        f"{p}model = {call}",
        f"{labels} = np.asarray({p}model.fit_predict({matrix}), dtype=int)",
        "",
        f"{p}clustered = {labels} >= 0",
        f"{p}n_clusters = len({{int(v) for v in {labels}.tolist() if int(v) >= 0}})",
        f"{p}sizes = {{}}",
        f"for {p}label in sorted(set({labels}.tolist())):",
        f'    {p}sizes["noise" if int({p}label) == -1 else str(int({p}label))] = '
        f"int(({labels} == {p}label).sum())",
        f"{p}metrics = {{",
        f'    "n_samples": len({labels}),',
        f'    "n_clusters": {p}n_clusters,',
        f'    "n_noise": int(({labels} == -1).sum()),',
        f'    "algorithm": {_py(algorithm)},',
        f'    "cluster_sizes": {p}sizes,',
        "}",
        f'if getattr({p}model, "inertia_", None) is not None:',
        f'    {p}metrics["inertia"] = float({p}model.inertia_)',
        f"if {p}n_clusters < 2 or {p}clustered.sum() < {p}n_clusters + 1:",
        f'    {p}metrics["silhouette_score"] = None',
        f'    {p}metrics["davies_bouldin_score"] = None',
        f'    {p}metrics["calinski_harabasz_score"] = None',
        f'    {p}metrics["metrics_note"] = (',
        '        "Need at least 2 clusters and enough non-noise samples '
        'for quality metrics."',
        "    )",
        "else:",
        f"    for {p}name, {p}score in (",
        '        ("silhouette_score", silhouette_score),',
        '        ("davies_bouldin_score", davies_bouldin_score),',
        '        ("calinski_harabasz_score", calinski_harabasz_score),',
        "    ):",
        "        try:",
        f"            {p}metrics[{p}name] = float("
        f"{p}score({matrix}[{p}clustered], {labels}[{p}clustered]))",
        "        except Exception:",
        f"            {p}metrics[{p}name] = None",
        "",
        f"{out_var} = {in_var}.copy()",
        f"{out_var}[{_py(label_column)}] = {labels}",
        f"print('clusters:', {p}metrics['n_clusters'], '| sizes:', {p}metrics['cluster_sizes'], "
        f"'| silhouette:', {p}metrics.get('silhouette_score'))",
    ]
    return lines


def _feature_rank_plan(
    params: dict, in_var: str, out_var: str, stem: str, model_stem: str
) -> Optional[List[str]]:
    """
    The importance ranking this node produced, written out — or None when the
    form asks for something the node rejects.

    Which importance the booster is asked for, how many rows to keep, whether
    zero-importance features are dropped and how far the numbers are rounded
    are all form fields. What stays is reading the importances off the booster
    and ordering them.
    """
    try:
        top_n = _rank_int_param(params, "top_n", "topN", "max_features", "maxFeatures",
                                default=25)
        precision = _rank_int_param(params, "precision", default=3)
    except ValueError:
        return None
    if top_n < 1 or precision < 0:
        # "top_n must be at least 1." / "precision must be >= 0." — the node's.
        return None

    importance_type = _rank_resolve_importance_type(
        pick(params, "importance_type", "importanceType")
    )
    ignore_zero = _rank_resolve_ignore_zero(params)

    p = f"{stem}_"
    booster = f"{model_stem}_model.booster_"
    names, scores, pairs = f"{p}feature_names", f"{p}scores", f"{p}pairs"

    lines = [
        f"{names} = [str(c) for c in ({model_stem}_train_config.get(\"feature_names\") or [])]",
        f"if not {names}:",
        f"    {names} = [str(c) for c in {booster}.feature_name()]",
        f"if not {names}:",
        f'    {names} = ["feature_" + str(i) for i in range({booster}.num_feature())]',
        "try:",
        f"    {scores} = np.asarray(",
        f"        {booster}.feature_importance(importance_type={_py(importance_type)}),",
        "        dtype=float,",
        "    )",
        f"except Exception as {p}error:",
        f'    raise ValueError("Could not read feature importance '
        f'({importance_type}).") from {p}error',
        f"if len({names}) != len({scores}):",
        f"    {p}n = min(len({names}), len({scores}))",
        f"    {names}, {scores} = {names}[:{p}n], {scores}[:{p}n]",
        "",
        f"{pairs} = list(zip({names}, {scores}))",
    ]
    if ignore_zero:
        lines.append(
            f"{pairs} = [(n, s) for n, s in {pairs} if float(s) != 0.0]"
        )
    lines += [
        f"{p}total = float(np.sum([float(s) for _, s in {pairs}]))",
        f"{pairs}.sort(key=lambda item: float(item[1]), reverse=True)",
        f"{p}ranked = []",
        f"for {p}rank, ({p}feature, {p}score) in enumerate({pairs}[:{top_n}], start=1):",
        f"    {p}pct = (float({p}score) / {p}total * 100.0) if {p}total > 0 else 0.0",
        f"    {p}ranked.append({{",
        f'        "rank": {p}rank,',
        f'        "feature": str({p}feature),',
        f'        "importance": round(float({p}score), {precision}),',
        f'        "importance_pct": round({p}pct, {precision}),',
        "    })",
        "",
        # Importances describe the model, not the rows: the frame passes
        # through and the ranking lands in its own dataframe.
        f"{out_var} = {in_var}",
        f"{p}importance_df = pd.DataFrame({p}ranked)",
        f"print('feature importance by', {_py(importance_type)}, '-', "
        f"len({p}ranked), 'of', len({names}), 'features')",
        f"print({p}importance_df.head({top_n}))",
    ]
    return lines


def _train_plan(
    params: dict,
    in_var: str,
    out_var: str,
    stem: str,
    ml_config: str,
    valid_expr: str,
) -> Optional[List[str]]:
    """
    The model this node fitted, written out — or None when the form doesn't
    name a task type the node accepts (it refuses to run without one).

    Every hyperparameter is a form field, so the estimator is constructed with
    its actual arguments rather than through a builder. Whether early stopping
    applies is settled here too: it needs both the setting and a Split Data
    holdout in this export. What stays is what the data decides — which
    columns are usable, and the fit itself.
    """
    task_type = _train_normalize_task_type(pick(params, "task_type", "taskType"))
    if not task_type:
        # 'task_type must be "classification" or "regression".' — the node's error.
        return None
    try:
        hyperparameters = _train_hyperparameters(params, task_type)
        rounds = _train_int_param(
            params, "early_stopping_rounds", "earlyStoppingRounds",
            default=_TRAIN_DEFAULTS["early_stopping_rounds"],
        )
    except ValueError:
        # A parameter that isn't a number; the node says which.
        return None

    p = f"{stem}_"
    target, features, work = f"{p}target", f"{p}feature_names", f"{p}work"
    estimator = "LGBMClassifier" if task_type == "classification" else "LGBMRegressor"
    early_stopping = truthy(pick(params, "use_early_stopping", "useEarlyStopping"))
    uses_holdout = early_stopping and valid_expr != "None"

    lines = [
        f"{target} = {ml_config}.get(\"target_column\")",
        f"if not {target}:",
        '    raise ValueError("target_column is required.")',
        # _resolve_feature_columns: the upstream selection when there is one,
        # otherwise every numeric column that isn't the target.
        f"{p}selected = {ml_config}.get(\"selected_features\")",
        f"if {p}selected:",
        f"    {features} = [",
        f"        str(c) for c in {p}selected",
        f"        if str(c) in {in_var}.columns and str(c) != {target}",
        "    ]",
        "else:",
        f"    {features} = [",
        f"        c for c in {in_var}.columns",
        f"        if c != {target} and pd.api.types.is_numeric_dtype({in_var}[c])",
        "    ]",
        f"{p}missing = [c for c in [{target}, *{features}] if c not in {in_var}.columns]",
        f"if {p}missing:",
        f'    raise ValueError(f"Columns not found in train data: {{{p}missing}}")',
        f"if not {features}:",
        '    raise ValueError("No feature columns available for training.")',
        f"{work} = {in_var}[[{target}, *{features}]].copy()",
        f"{work} = {work}.dropna(subset=[{target}, *{features}])",
        f"if {work}.empty:",
        '    raise ValueError("No rows remain after dropping nulls in target and features.")',
        f"{p}X = {work}[{features}]",
    ]
    if task_type == "classification":
        lines += [
            f"if not pd.api.types.is_numeric_dtype({work}[{target}]):",
            '    raise ValueError("Classification target must be numeric. '
            'Encode labels in a preprocessing node.")',
            f"{p}y = {work}[{target}].to_numpy()",
        ]
    else:
        lines += [
            f'{p}y = pd.to_numeric({work}[{target}], errors="coerce").to_numpy(dtype=float)',
            f"if np.isnan({p}y).any():",
            '    raise ValueError("Regression target must be numeric.")',
        ]

    arguments = "".join(
        f"    {name}={_py(value)},\n" for name, value in hyperparameters.items()
    )
    lines += [
        "",
        f"{p}model = {estimator}(",
        *arguments.rstrip("\n").split("\n"),
        "    verbosity=-1,",
        ")",
    ]

    if uses_holdout:
        valid = f"{p}valid"
        lines += [
            # Early stopping evaluates on the Split Data holdout; it is never
            # fitted on.
            f"{valid} = {valid_expr}[[{target}, *{features}]].dropna("
            f"subset=[{target}, *{features}])",
        ]
        if task_type == "classification":
            lines.append(f"{p}valid_y = {valid}[{target}].to_numpy()")
        else:
            lines.append(
                f'{p}valid_y = pd.to_numeric({valid}[{target}], errors="coerce")'
                ".to_numpy(dtype=float)"
            )
        lines += [
            f"{p}model.fit(",
            f"    {p}X, {p}y,",
            f"    eval_set=[({p}X, {p}y), ({valid}[{features}], {p}valid_y)],",
            '    eval_names=["train", "valid"],',
            f"    callbacks=[lgb.early_stopping({rounds}, verbose=False)],",
            ")",
        ]
    else:
        lines += [
            f"{p}model.fit(",
            f"    {p}X, {p}y,",
            f"    eval_set=[({p}X, {p}y)],",
            '    eval_names=["train"],',
            ")",
        ]

    lines += [
        "",
        f"{p}history = {{}}",
        f'for {p}dataset, {p}scores in (getattr({p}model, "evals_result_", None) or {{}}).items():',
        f"    for {p}metric, {p}values in {p}scores.items():",
        f'        {p}history[{p}dataset + "_" + {p}metric] = [float(v) for v in {p}values]',
        f"{p}training_metrics = {{",
        f'    "eval_history": {p}history,',
        f'    "best_iteration": getattr({p}model, "best_iteration_", None),',
        '    "status": "complete",',
        "}",
        f"{p}train_config = {{",
        f'    "task_type": {_py(task_type)},',
        f'    "target_column": {target},',
        f'    "feature_names": {features},',
        f'    "hyperparameters": {_py(hyperparameters)},',
        f'    "use_early_stopping": {uses_holdout!r},',
        f'    "early_stopping_rounds": {rounds if early_stopping else None!r},',
        '    "status": "complete",',
        '    "library": "lightgbm",',
        '    "lightgbm_version": lgb.__version__,',
        "}",
        # A model isn't a dataframe; the frame passes through so downstream
        # nodes still have data.
        f"{out_var} = {in_var}",
        f"print('trained:', {_py(task_type)}, '| features:', len({features}), "
        f"'| rows:', len({p}X))",
    ]
    return lines


def _train_task_type(params: dict) -> Optional[str]:
    """
    The task type a Train node was configured with, or None when it isn't one
    the node accepts (it raises for that, so the export must not narrow on it).

    Unlike everything else in the ML chain this is NOT read from a runtime
    ml_config: run_train takes it from the Train node's own form and refuses
    to run without it, so it is known here — and so, by extension, is the
    task_type of the train_config every downstream step reads.
    """
    return _train_normalize_task_type(pick(params, "task_type", "taskType"))


_PREPROCESS_SCALER_CALLS = {
    "standard": "StandardScaler()",
    "robust": "RobustScaler()",
    "minmax": "MinMaxScaler()",
}
_PREPROCESS_ENCODER_CALLS = {
    "onehot": 'OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False)',
    "ordinal": 'OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)',
}


def _preprocess_settings(params: dict) -> Optional[dict]:
    """
    What this node was actually configured to do, resolved through
    preprocess.py's own normalizers. None when the configuration needs the
    univariate-selection machinery, which is real logic rather than a setting
    and stays on the embedded path.
    """
    if _pp_normalize_selection_method(
        pick(params, "selection_method", "selectionMethod", "method")
    ) != "none":
        return None

    default_encoder = _pp_normalize_encoder_name(
        pick(params, "categorical_encoder", "categoricalEncoder", default="none")
    )
    overrides = pick(params, "categorical_encoders", "categoricalEncoders", default={})
    if not isinstance(overrides, dict):
        overrides = {}
    overrides = {
        str(column): _pp_normalize_encoder_name(name)
        for column, name in overrides.items()
    }

    drop_constant = truthy(
        pick(params, "drop_constant", "dropConstant", default=True), default=True
    )
    threshold = pick(params, "variance_threshold", "varianceThreshold", default=0.0)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        # "variance_threshold must be a number." — the node's error.
        return None

    return {
        "scaler": str(
            pick(params, "numeric_scaler", "numericScaler", default="none")
        ).strip().lower(),
        "default_encoder": default_encoder,
        "overrides": overrides,
        "drop_constant": drop_constant,
        "variance_threshold": threshold,
        "encode_target": truthy(
            pick(params, "encode_target", "encodeTarget", default=True), default=True
        ),
    }


def _preprocess_encoder_lines(settings: dict, prefix: str) -> List[str]:
    """
    The per-column transformer list. A single encoder for every categorical
    column is one comprehension; a per-column override map needs the names it
    can actually produce, and nothing else.
    """
    column = f"{prefix}column"
    encoders = {settings["default_encoder"], *settings["overrides"].values()}
    encoders.discard("none")

    if not encoders:
        return [
            "# categorical_encoder=none: these columns get no transformer, so",
            '# ColumnTransformer\'s remainder="drop" leaves them out of the output.',
        ]

    if not settings["overrides"] and settings["default_encoder"] != "none":
        call = _PREPROCESS_ENCODER_CALLS.get(settings["default_encoder"])
        step = call or "_CategoricalLabelEncoder()"
        return [
            f"for {column} in {prefix}categorical:",
            f"    {prefix}transformers.append((",
            f'        "cat_" + re.sub(r"[^\\w]+", "_", {column}).strip("_"),',
            f'        Pipeline([("encoder", {step})]),',
            f"        [{column}],",
            "    ))",
        ]

    name = f"{prefix}encoder_name"
    lines = [
        f"for {column} in {prefix}categorical:",
        f"    {name} = {_py_dict(settings['overrides'])}.get("
        f"{column}, {_py(settings['default_encoder'])})",
    ]
    branch = "if"
    for encoder in sorted(encoders):
        call = _PREPROCESS_ENCODER_CALLS.get(encoder) or "_CategoricalLabelEncoder()"
        lines += [
            f"    {branch} {name} == {_py(encoder)}:",
            f"        {prefix}step = {call}",
        ]
        branch = "elif"
    lines += [
        "    else:",
        f"        continue  # this column is configured with no encoder",
        f"    {prefix}transformers.append((",
        f'        "cat_" + re.sub(r"[^\\w]+", "_", {column}).strip("_"),',
        f'        Pipeline([("encoder", {prefix}step)]),',
        f"        [{column}],",
        "    ))",
    ]
    return lines


def _preprocess_plan(
    params: dict, in_var: str, out_var: str, stem: str, ml_config: str
) -> Optional[Tuple[List[str], FrozenSet[str]]]:
    """
    (lines, the helper groups they still call) for the preprocessing this node
    was configured to do — or None when the configuration needs the embedded
    block after all.

    What the form settles is emitted as itself: which scaler, which encoder
    per column, whether constant columns are dropped, whether the target is
    label-encoded. What the DATA settles stays in the script: which of the
    selected features are numeric, what categories each column has, and the
    fitted transformers themselves, which the downstream Train / Evaluate /
    Predict steps need in order to transform new rows the same way.
    """
    if ml_config.strip() == "{}":
        # Nothing upstream supplies an ml_config, so there is no target and no
        # feature list to write anything against. run_fit_preprocess says so.
        return None
    settings = _preprocess_settings(params)
    if settings is None:
        return None
    if settings["scaler"] not in ("none", *_PREPROCESS_SCALER_CALLS):
        return None

    p = f"{stem}_"
    groups: set = set()
    if "label" in {settings["default_encoder"], *settings["overrides"].values()}:
        groups.add("label_encoder")

    target, features = f"{p}target", f"{p}features"
    numeric, categorical = f"{p}numeric", f"{p}categorical"
    carried, work = f"{p}passthrough", f"{p}work"

    lines = [
        f"{target} = {ml_config}[\"target_column\"]",
        f"{features} = [",
        f"    str(c) for c in ({ml_config}.get(\"selected_features\") or [])",
        f"    if str(c) in {in_var}.columns and str(c) != {target}",
        "]",
        f"if not {features}:",
        '    raise ValueError("Upstream selected_features did not match any columns in the data.")',
        # _split_column_types: which of them are numeric is a property of the
        # data, not of the form.
        f"{numeric} = [c for c in {features} if pd.api.types.is_numeric_dtype({in_var}[c])]",
        f"{categorical} = [c for c in {features} if c not in {numeric}]",
        f"{carried} = [",
        f"    str(c) for c in ({ml_config}.get(\"passthrough_columns\") or [])",
        f"    if str(c).strip() and str(c) in {in_var}.columns",
        f"    and str(c) != {target} and str(c) not in {features}",
        "]",
        f"{work} = {in_var}[[{target}, *{features}, *{carried}]].dropna(subset=[{target}]).copy()",
        f"if {work}.empty:",
        '    raise ValueError("No rows remain after dropping null targets.")',
    ]

    scaler_call = _PREPROCESS_SCALER_CALLS.get(settings["scaler"])
    numeric_step = (
        f'Pipeline([("scaler", {scaler_call})])' if scaler_call else '"passthrough"'
    )
    lines += [
        f"{p}transformers = []",
        f"if {numeric}:",
        f"    {p}transformers.append((\"num\", {numeric_step}, {numeric}))",
    ]
    lines += _preprocess_encoder_lines(settings, p)
    lines += [
        f"if not {p}transformers:",
        '    raise ValueError("No feature columns available for preprocessing.")',
        "",
        f"{p}steps = [(\"preprocess\", ColumnTransformer(",
        f"    transformers={p}transformers,",
        '    remainder="drop",',
        "    verbose_feature_names_out=True,",
        "))]",
    ]
    if settings["drop_constant"]:
        lines.append(
            f'{p}steps.append(("variance", '
            f"VarianceThreshold(threshold={settings['variance_threshold']!r})))"
        )
    lines += [
        f"{p}pipeline = Pipeline({p}steps)",
        "",
        f"{p}X = {work}[{features}]",
        f"{p}pipeline.fit({p}X)",
        f"{p}feature_names = list({p}pipeline.named_steps[\"preprocess\"].get_feature_names_out())",
    ]
    if settings["drop_constant"]:
        lines += [
            f'{p}kept = {p}pipeline.named_steps["variance"].get_support()',
            f"{p}feature_names = [n for n, keep in zip({p}feature_names, {p}kept) if keep]",
        ]
    lines.append(f"{p}encoded = {p}pipeline.transform({p}X)")

    lines += ["", f"{p}task_type = {ml_config}[\"task_type\"]"]
    lines += _preprocess_target_lines(settings, p, work, target)

    lines += [
        "",
        f"{out_var} = pd.DataFrame({p}encoded, columns={p}feature_names, index={work}.index)",
        f"{out_var}[{target}] = {p}target_values",
        f"for {p}column in {carried}:",
        f"    if {p}column not in {out_var}.columns:",
        f"        {out_var}[{p}column] = {work}[{p}column].values",
        f"{out_var} = {out_var}[[*{p}feature_names, {target}, "
        f"*[c for c in {carried} if c != {target}]]]",
        "",
        # Downstream Train reads selected_features; Evaluate and Predict need
        # the fitted pipeline and the target encoder to treat new rows the
        # same way, so they travel as script variables.
        f"{p}ml_config = dict({ml_config})",
        f"{p}ml_config[\"selected_features\"] = {p}feature_names",
        f'{p}ml_config["status"] = "complete"',
        f"{p}preprocessor = {{",
        f'    "pipeline": {p}pipeline,',
        '    "feature_selector": None,',
        f'    "target_encoder": {p}target_encoder,',
        f'    "target_column": {target},',
        f'    "feature_columns": {features},',
        f'    "passthrough_columns": {carried},',
        f'    "output_feature_names": {p}feature_names,',
        f'    "ml_config": {p}ml_config,',
        "}",
        f"print('encoded features:', len({p}feature_names), "
        f"'| rows:', len({out_var}), '| task:', {p}task_type)",
    ]
    return lines, frozenset(groups)


def _preprocess_target_lines(settings: dict, p: str, work: str, target: str) -> List[str]:
    """_encode_target, for the encode_target setting this node actually has."""
    values, encoder = f"{p}target_values", f"{p}target_encoder"
    lines = [
        f'if {p}task_type != "classification":',
        f'    {values} = pd.to_numeric({work}[{target}], errors="coerce").to_numpy(dtype=float)',
        f"    if np.isnan({values}).any():",
        '        raise ValueError("Regression target must be numeric.")',
        f"    {encoder} = None",
    ]
    if settings["encode_target"]:
        lines += [
            "else:",
            f"    {encoder} = LabelEncoder()",
            f"    {values} = {encoder}.fit_transform({work}[{target}].astype(str))",
        ]
    else:
        lines += [
            "else:",
            f"    if not pd.api.types.is_numeric_dtype({work}[{target}]):",
            '        raise ValueError("Classification target must be numeric when '
            'encode_target is disabled.")',
            f"    {values} = {work}[{target}].to_numpy()",
            f"    {encoder} = None",
        ]
    return lines


def _preprocess_helper_selector(params: dict) -> FrozenSet[str]:
    """
    Which optional halves of the preprocess block this node can actually
    reach. Both are decided by the form:

      - univariate selection — _apply_feature_selection returns before it
        touches a scorer when the method is "none" (the default), so the
        score tables, the selector builder and _json_safe (used only to
        serialise the selector's params and scores) are unreachable.
      - the label encoder — _build_encoder_step only constructs
        _CategoricalLabelEncoder for an encoder named "label", and the names
        it can be handed are the form's default plus its per-column
        overrides.

    The fit pipeline itself is the rest of the block and always travels:
    what it builds depends on which columns turn out to be numeric or
    categorical, which is a property of the data.
    """
    groups = set()

    method = _pp_normalize_selection_method(
        pick(params, "selection_method", "selectionMethod", "method")
    )
    if method != "none":
        groups.add("feature_selection")

    encoders = {
        _pp_normalize_encoder_name(
            pick(params, "categorical_encoder", "categoricalEncoder", default="none")
        )
    }
    per_column = pick(params, "categorical_encoders", "categoricalEncoders", default={})
    if isinstance(per_column, dict):
        encoders |= {_pp_normalize_encoder_name(v) for v in per_column.values()}
    if "label" in encoders:
        groups.add("label_encoder")

    return frozenset(groups)


def _feature_select_target(params: dict) -> Optional[str]:
    """
    _schema_resolve_target_column: the configured target, else the ancestor
    ml_config's (ir.py resolves that at export time). None when neither is
    set — the node raises "target_column is required." and so must the
    export.
    """
    target = pick(params, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    upstream = params.get("_upstream_target")
    return str(upstream) if upstream else None


def _feature_select_task_type(params: dict) -> Optional[str]:
    """
    The task type when the form (or the ancestor ml_config) names one, None
    when it is left on "auto" and has to be read off the target's own values
    at runtime.
    """
    raw = (
        pick(params, "task_type", "taskType")
        or params.get("_upstream_task_type")
        or "auto"
    )
    if _fs_normalize_task_type(raw) == "auto":
        return None
    return _fs_normalize_task_type(raw, default="classification")


def _feature_select_detect_task_lines(frame: str, target: str, prefix: str) -> List[str]:
    """
    _normalize_target_series + _detect_task_type, for a target left on
    "auto": whether a column is a label or a measurement is a question about
    its values, so this is the one part of the schema the form can't answer.
    """
    values = f"{prefix}target_values"
    return [
        f"{values} = {frame}[{_py(target)}]",
        f"if pd.api.types.is_string_dtype({values}) or {values}.dtype == object:",
        f'    {values} = {values}.astype("string")',
        f'    {values} = {values}.mask({values}.str.strip() == "", pd.NA)',
        f"{values} = {values}.dropna()",
        f"if not pd.api.types.is_numeric_dtype({values}):",
        f'    {prefix}task_type = "classification"',
        f"elif {values}.empty:",
        f'    {prefix}task_type = "regression"',
        f"elif {values}.nunique() <= 20 and ({values} % 1 == 0).all():",
        f'    {prefix}task_type = "classification"',
        "else:",
        f'    {prefix}task_type = "regression"',
    ]


def _feature_select_plan(
    params: dict, in_var: str, out_var: str, stem: str
) -> Optional[List[str]]:
    """
    The modeling schema this node describes, written out — or None when the
    node would raise (no target anywhere, or a feature_columns field that
    isn't a list) and the raw config should go to the real
    run_feature_schema.

    Reading the form is the bulk of what execute_feature_schema does, and
    all of it is settled here: the target, the passthrough and ignored
    columns, whether an explicit feature list was picked, and the task type
    unless it was left on "auto". What survives is the part that genuinely
    reads the frame — which columns are actually there, and, for "auto",
    what the target's values look like.
    """
    target = _feature_select_target(params)
    if target is None:
        return None

    raw_explicit = pick(params, "feature_columns", "featureColumns")
    if raw_explicit is not None and not isinstance(raw_explicit, list):
        # "feature_columns must be a list of column names." — the node's error.
        return None
    explicit = _fs_explicit_feature_columns(params)

    passthrough = _fs_passthrough_columns(params)
    ignored = _fs_ignored_columns(params)
    id_column = _fs_id_column(params)
    prefix = f"{stem}_"

    missing_target = _py('target_column not found: "%s"' % target)
    candidates = f"{prefix}candidates"
    features = f"{prefix}features"
    skip = "{" + ", ".join(_py(c) for c in sorted({target, *passthrough, *ignored})) + "}"

    lines = [
        f"{out_var} = {in_var}  # schema node: validates and describes, no row transform",
        f"{candidates} = [str(c) for c in {out_var}.columns if str(c) not in {skip}]",
    ]
    if explicit is None:
        lines.append(f"{features} = {candidates}")
    else:
        lines.append(
            f"{features} = [str(c) for c in {_py_list(explicit)} "
            f"if str(c) in {out_var}.columns and str(c) != {_py(target)}]"
        )
    lines += [
        f"if not {features}:",
        '    raise ValueError(',
        '        "No feature columns in schema. Set feature_columns or ensure columns exist "',
        '        "besides target, passthrough, and ignored."',
        "    )",
        f"if {_py(target)} not in {out_var}.columns:",
        f"    raise ValueError({missing_target})",
    ]
    # _validate_schema_columns, for the two lists that are only there when
    # the node was configured with them. Its feature-column check can't fire:
    # the features above are drawn from the frame either way.
    for columns, label in ((passthrough, "passthrough"), (ignored, "ignored")):
        if not columns:
            continue
        missing = f"{prefix}missing"
        lines += [
            f"{missing} = [c for c in {_py_list(columns)} if c not in {out_var}.columns]",
            f"if {missing}:",
            f"    raise ValueError(f'{label} column not found: \"{{{missing}[0]}}\"')",
        ]

    task_type = _feature_select_task_type(params)
    if task_type is None:
        lines += _feature_select_detect_task_lines(out_var, target, prefix)
        task_expression = f"{prefix}task_type"
    else:
        task_expression = _py(task_type)

    feature_columns = _py_list(explicit) if explicit else features
    lines += [
        f"{prefix}ml_config = {{",
        f"    \"target_column\": {_py(target)},",
        f"    \"task_type\": {task_expression},",
        f"    \"id_column\": {_py(id_column)},",
        f"    \"passthrough_columns\": {_py_list(passthrough)},",
        f"    \"ignored_columns\": {_py_list(ignored)},",
        f"    \"exclude_columns\": {_py_list(ignored)},",
        f"    \"feature_columns\": {feature_columns},",
        f"    \"candidate_features\": {candidates},",
        f"    \"selected_features\": {features},",
        f"    \"n_candidates\": len({candidates}),",
        f"    \"n_selected\": len({features}),",
        '    "status": "complete",',
        "}",
        f"print('target:', {prefix}ml_config['target_column'], "
        f"'| task:', {prefix}ml_config['task_type'], "
        f"'| features:', {prefix}ml_config['n_selected'], 'of', {prefix}ml_config['n_candidates'])",
    ]
    return lines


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


def _cleaning_enabled_steps(params: dict) -> List[Tuple[str, dict]]:
    """
    (step name, config) for every enabled step, in the configured order —
    the exact sequence _run_pipeline would dispatch, minus the legacy
    "dtypes" step it skips outright. A step whose name is missing is kept
    (as ""), so the inline renderers below decline it and the export falls
    back to the real _run_pipeline, which raises the node's own error.
    """
    pipeline = pick(params, "cleaning_pipeline", "cleaningPipeline", default=[]) or []
    if not isinstance(pipeline, list):
        return []
    steps: List[Tuple[str, dict]] = []
    for item in pipeline:
        if not isinstance(item, dict) or not _cleaning_step_is_enabled(item):
            continue
        name = str(item.get("step") or "")
        if name == "dtypes":
            continue
        steps.append((name, dict(item.get("config") or {})))
    return steps


def _cleaning_string_like_columns_lines(frame: str, prefix: str, var: str) -> List[str]:
    """
    The columns _string_like_columns() picks when a step's own column list is
    left empty — text, categorical and object columns, decided on the frame
    at hand because dtypes aren't knowable at export time.
    """
    column = f"{prefix}column"
    return [
        f"{var} = [",
        f"    {column} for {column} in {frame}.columns",
        f"    if pd.api.types.is_string_dtype({frame}[{column}])",
        f"    or isinstance({frame}[{column}].dtype, pd.CategoricalDtype)",
        f"    or {frame}[{column}].dtype == object",
        "]",
    ]


def _cleaning_duplicates_lines(cfg: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    mode = str(cfg.get("mode", "all")).strip().lower()
    subset_raw = (
        cfg.get("subset_columns")
        or cfg.get("subsetColumns")
        or cfg.get("subset")
        or []
    )
    if isinstance(subset_raw, str):
        subset = [c.strip() for c in subset_raw.split(",") if c.strip()]
    else:
        subset = [str(c) for c in subset_raw] if subset_raw is not None else []
    if mode == "subset":
        if not subset:
            # The node raises for "by column" with no columns; leave that to it.
            return None
        return [
            f"{out} = {src}.drop_duplicates(subset={_py_list(subset)}, "
            'keep="first").reset_index(drop=True)'
        ]
    return [f'{out} = {src}.drop_duplicates(keep="first").reset_index(drop=True)']


def _cleaning_missing_values_lines(cfg: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    strategy = str(cfg.get("strategy", "fill_mean")).strip().lower()
    column = f"{prefix}column"
    series = f"{out}[{column}]"

    if strategy == "drop_rows":
        return [f'{out} = {src}.dropna(how="any").reset_index(drop=True)']

    if strategy == "drop_columns":
        if cfg.get("drop_columns_max_null_fraction") is not None:
            raw = cfg["drop_columns_max_null_fraction"]
        elif cfg.get("dropColumnsMaxNullFraction") is not None:
            raw = cfg["dropColumnsMaxNullFraction"]
        else:
            raw = 0.5
        try:
            max_fraction = float(raw)
        except (TypeError, ValueError):
            return None
        fraction = f"{prefix}null_fraction"
        return [
            f"{out} = {src}",
            f"if len({out}):",
            f"    {fraction} = {out}.isna().mean()",
            f"    {out} = {out}.drop(",
            f"        columns={fraction}[{fraction} > {max_fraction!r}].index.tolist(),",
            '        errors="ignore",',
            "    )",
        ]

    if strategy in ("fill_mean", "fill_median"):
        stat = "mean" if strategy == "fill_mean" else "median"
        return [
            f"{out} = {src}.copy()",
            f"for {column} in {out}.columns:",
            f"    if pd.api.types.is_numeric_dtype({series}):",
            f"        {series} = {series}.fillna({series}.{stat}())",
        ]

    if strategy == "fill_mode":
        modes = f"{prefix}modes"
        return [
            f"{out} = {src}.copy()",
            f"for {column} in {out}.columns:",
            f"    {modes} = {series}.mode(dropna=True)",
            f"    if len({modes}) > 0:",
            f"        {series} = {series}.fillna({modes}.iloc[0])",
        ]

    if strategy == "fill_constant":
        constant = cfg.get("fill_constant_value", cfg.get("fillConstantValue", "0"))
        if isinstance(constant, bool) or not isinstance(constant, (str, int, float)):
            return None
        # The node parses the configured constant with pd.to_numeric once and
        # falls back to the raw text when it isn't a number — pure, and known
        # here, so the export carries the resulting literals instead of the
        # parsing.
        try:
            parsed = pd.to_numeric(constant, errors="coerce")
        except (TypeError, ValueError):
            return None
        if pd.isna(parsed):
            numeric_fill = constant
        else:
            numeric_fill = parsed.item() if hasattr(parsed, "item") else parsed
        if type(numeric_fill) is type(constant) and numeric_fill == constant:
            return [f"{out} = {src}.fillna({_py(constant)})"]
        return [
            f"{out} = {src}.copy()",
            f"for {column} in {out}.columns:",
            f"    if pd.api.types.is_numeric_dtype({series}):",
            f"        {series} = {series}.fillna({_py(numeric_fill)})",
            "    else:",
            f"        {series} = {series}.fillna({_py(constant)})",
        ]

    if strategy in ("ffill", "forward_fill"):
        return [f"{out} = {src}.ffill()"]

    if strategy in ("bfill", "backward_fill"):
        return [f"{out} = {src}.bfill()"]

    return None


def _cleaning_text_clean_lines(cfg: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    trim = _cleaning_coerce_bool(cfg.get("trim_whitespace", cfg.get("trimWhitespace", False)))
    case_mode = _cleaning_normalize_case_mode(
        cfg.get("case_normalization") or cfg.get("caseNormalization") or "none"
    )
    remove_special = _cleaning_coerce_bool(
        cfg.get("remove_special_characters", cfg.get("removeSpecialCharacters", False))
    )
    standardize_spacing = _cleaning_coerce_bool(
        cfg.get("standardize_spacing", cfg.get("standardizeSpacing", False))
    )
    columns = _cleaning_column_name_list(
        cfg.get("columns", cfg.get("text_columns", cfg.get("textColumns")))
    )

    column = f"{prefix}column"
    mask = f"{prefix}mask"
    text = f"{prefix}text"
    targets = f"{prefix}text_columns"

    lines = [f"{out} = {src}.copy()"]
    if columns:
        lines.append(f"{targets} = {_py_list(columns)}")
    else:
        lines += _cleaning_string_like_columns_lines(out, prefix, targets)
    # Only the non-null values are touched, and they go back into the column
    # they came from — the node's _clean_text_series, which leaves NaN as NaN
    # rather than turning it into the string "nan".
    lines += [
        f"for {column} in {targets}:",
        f"    {mask} = {out}[{column}].notna()",
        f"    if not {mask}.any():",
        "        continue",
        f'    {text} = {out}.loc[{mask}, {column}].astype("string")',
    ]
    if trim:
        lines.append(f"    {text} = {text}.str.strip()")
    if case_mode == "lower":
        lines.append(f"    {text} = {text}.str.lower()")
    elif case_mode == "upper":
        lines.append(f"    {text} = {text}.str.upper()")
    if remove_special:
        lines.append(f'    {text} = {text}.str.replace(r"[^0-9a-zA-Z\\s]", "", regex=True)')
    if standardize_spacing:
        lines.append(f'    {text} = {text}.str.replace(r"\\s+", " ", regex=True)')
    lines.append(f"    {out}.loc[{mask}, {column}] = {text}")
    return lines


def _cleaning_column_names_lines(cfg: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    style = cfg.get("style") or cfg.get("column_name_style") or cfg.get("columnNameStyle")
    if style is None:
        style = "snake_case"
    if str(style).strip().lower() not in ("snake_case", "lower_underscore"):
        return None

    column = f"{prefix}column"
    base = f"{prefix}base"
    name = f"{prefix}name"
    suffix = f"{prefix}suffix"
    used = f"{prefix}used"
    names = f"{prefix}names"
    return [
        f"{used} = set()",
        f"{names} = []",
        f"for {column} in {src}.columns:",
        f'    {base} = re.sub(r"[^\\w\\s-]", "", str({column}), flags=re.UNICODE)',
        f'    {base} = re.sub(r"[-\\s]+", "_", {base}.strip())',
        f'    {base} = re.sub(r"_+", "_", {base}).lower().strip("_") or "column"',
        f"    {name} = {base}",
        f"    {suffix} = 1",
        f"    while {name} in {used}:",
        f"        {suffix} += 1",
        f'        {name} = {base} + "_" + str({suffix})',
        f"    {used}.add({name})",
        f"    {names}.append({name})",
        f"{out} = {src}.copy()",
        f"{out}.columns = {names}",
    ]


def _cleaning_float_config(cfg: dict, *keys: str, default: float) -> Optional[float]:
    for key in keys:
        if cfg.get(key) is not None:
            try:
                return float(cfg[key])
            except (TypeError, ValueError):
                return None
    return default


def _cleaning_outliers_lines(cfg: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    mode = str(
        cfg.get("mode")
        or cfg.get("outlier_mode")
        or cfg.get("outlierMode")
        or "remove_iqr"
    ).strip().lower()
    columns = _cleaning_column_name_list(
        cfg.get("columns") or cfg.get("outlier_columns") or cfg.get("outlierColumns") or []
    )
    multiplier = _cleaning_float_config(cfg, "iqr_multiplier", "iqrMultiplier", default=1.5)
    threshold = _cleaning_float_config(cfg, "z_threshold", "zThreshold", default=3.0)
    if multiplier is None or threshold is None:
        return None

    column = f"{prefix}column"
    numeric = f"{prefix}numeric_columns"
    values = f"{prefix}values"
    q1, q3, iqr = f"{prefix}q1", f"{prefix}q3", f"{prefix}iqr"
    # Which of the configured columns are numeric is a property of the data,
    # not of the config — hence the runtime list, and the guard that leaves a
    # frame with no numeric columns untouched the way the node does. Names the
    # frame may not have are only worth screening out when the step named
    # them itself; "every column" can't name one that isn't there.
    if columns:
        candidates = _py_list(columns)
        present = f"{column} in {src}.columns and "
    else:
        candidates = f"{src}.columns"
        present = ""
    lines = [
        f"{numeric} = [",
        f"    {column} for {column} in {candidates}",
        f"    if {present}pd.api.types.is_numeric_dtype({src}[{column}])",
        "]",
        f"{out} = {src}.copy()",
        f"if {numeric}:",
    ]
    quantiles = [
        f'    {values} = pd.to_numeric({out}[{column}], errors="coerce")',
        f"    {q1} = {values}.quantile(0.25)",
        f"    {q3} = {values}.quantile(0.75)",
        f"    {iqr} = {q3} - {q1}",
    ]

    if mode == "remove_iqr":
        keep = f"{prefix}keep"
        lines.append(f"    {keep} = pd.Series(True, index={out}.index)")
        lines.append(f"    for {column} in {numeric}:")
        lines += [f"    {line}" for line in quantiles]
        lines.append(
            f"        {keep} &= (({values} >= {q1} - {multiplier!r} * {iqr}) "
            f"& ({values} <= {q3} + {multiplier!r} * {iqr})) | {values}.isna()"
        )
        lines.append(f"    {out} = {out}.loc[{keep}].reset_index(drop=True)")
        return lines

    if mode in ("winsorize_iqr", "cap_iqr", "iqr_winsorize"):
        lines.append(f"    for {column} in {numeric}:")
        lines += [f"    {line}" for line in quantiles]
        lines.append(
            f"        {out}[{column}] = {values}.clip("
            f"lower={q1} - {multiplier!r} * {iqr}, upper={q3} + {multiplier!r} * {iqr})"
        )
        return lines

    if mode in ("z_flag", "flag_z", "zscore_flag"):
        flags = f"{prefix}flags"
        deviation = f"{prefix}std"
        lines += [
            f"    {flags} = pd.Series(False, index={out}.index)",
            f"    for {column} in {numeric}:",
            f'        {values} = pd.to_numeric({out}[{column}], errors="coerce")',
            f"        {deviation} = {values}.std(ddof=0)",
            f"        if {deviation} == 0 or pd.isna({deviation}):",
            "            continue",
            f"        {flags} |= ({values} - {values}.mean()).abs() / {deviation} > {threshold!r}",
            f'    {out}["_cleaning_outlier_zscore"] = {flags}',
        ]
        return lines

    return None


def _cleaning_mapped_to_literal(value: Any) -> Optional[str]:
    """The coerced replacement value as a Python literal, or None if it isn't one."""
    if value is None:
        return "None"
    if value is pd.NA:
        return "pd.NA"
    if isinstance(value, (bool, int, float, str)):
        return _py(value)
    return None


def _cleaning_value_mapping_apply(
    out: str, column_expr: str, mask: str, from_set: str, to_literal: str, indent: str
) -> List[str]:
    """
    Replace the matching labels in one column. The retry on object dtype is
    the node's: writing a string into a numeric column (or NA into an int
    one) raises, and widening the column first is what makes it land.
    """
    return [
        f'{indent}{mask} = {out}[{column_expr}].astype("string").str.strip().str.lower()'
        f".isin({from_set})",
        f"{indent}try:",
        f"{indent}    {out}.loc[{mask}, {column_expr}] = {to_literal}",
        f"{indent}except (TypeError, ValueError):",
        f"{indent}    {out}[{column_expr}] = {out}[{column_expr}].astype(object)",
        f"{indent}    {out}.loc[{mask}, {column_expr}] = {to_literal}",
    ]


def _cleaning_value_mapping_lines(cfg: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    mappings = (
        cfg.get("mappings")
        or cfg.get("value_mappings")
        or cfg.get("valueMappings")
        or []
    )
    if not isinstance(mappings, list):
        return None

    mask = f"{prefix}mask"
    targets = f"{prefix}mapping_columns"
    lines = [f"{out} = {src}.copy()"]
    for mapping in mappings:
        if not isinstance(mapping, dict):
            continue
        from_values = _cleaning_split_mapping_from(_cleaning_value_mapping_from_raw(mapping))
        if not from_values:
            continue
        to_literal = _cleaning_mapped_to_literal(
            _cleaning_coerce_mapped_to(_cleaning_value_mapping_to_raw(mapping))
        )
        if to_literal is None:
            return None
        from_set = "{" + ", ".join(_py(v) for v in sorted({f.lower() for f in from_values})) + "}"
        column = mapping.get("column")
        if column:
            lines += _cleaning_value_mapping_apply(
                out, _py(str(column)), mask, from_set, to_literal, ""
            )
        else:
            # No column named: the node maps across every text-like column.
            lines += _cleaning_string_like_columns_lines(out, prefix, targets)
            lines.append(f"for {prefix}column in {targets}:")
            lines += _cleaning_value_mapping_apply(
                out, f"{prefix}column", mask, from_set, to_literal, "    "
            )
    return lines


def _cleaning_validation_lines(cfg: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    rules = _cleaning_validation_rules_list(cfg)
    action = _cleaning_validation_invalid_action(cfg)
    if not rules:
        return [f"{out} = {src}"]
    if action not in ("drop", "flag", "error_output", "error"):
        return None

    invalid = f"{prefix}invalid"
    values = f"{prefix}values"
    lines = [f"{invalid} = pd.Series(False, index={src}.index)"]

    for rule in rules:
        if not isinstance(rule, dict):
            continue
        kind = _cleaning_validation_rule_kind(rule)
        column = rule.get("column")
        if not column:
            # The node raises for a rule with no column; leave that to it.
            return None
        column_expr = _py(str(column))

        if kind == "between":
            terms = [f"{values}.isna()"]
            try:
                if rule.get("min") is not None:
                    terms.append(f"({values} < {float(rule['min'])!r})")
                if rule.get("max") is not None:
                    terms.append(f"({values} > {float(rule['max'])!r})")
            except (TypeError, ValueError):
                return None
            lines.append(f'{values} = pd.to_numeric({src}[{column_expr}], errors="coerce")')
            lines.append(f"{invalid} |= " + " | ".join(terms))
        elif kind == "contains":
            needle = str(rule.get("value", ""))
            if needle == "":
                # An empty needle matches every row, so nothing is invalid.
                continue
            lines.append(
                f'{invalid} |= ~{src}[{column_expr}].astype("string").fillna("")'
                f".str.contains({_py(needle)}, regex=False)"
            )
        elif kind in ("gt", "gte"):
            if rule.get("value") is None:
                return None
            try:
                bound = float(rule["value"])
            except (TypeError, ValueError):
                return None
            operator = ">" if kind == "gt" else ">="
            lines.append(f'{values} = pd.to_numeric({src}[{column_expr}], errors="coerce")')
            lines.append(f"{invalid} |= ~({values} {operator} {bound!r}) | {values}.isna()")
        else:
            return None

    if action == "flag":
        lines += [
            f"{out} = {src}.copy()",
            f'{out}["_validation_invalid"] = {invalid}',
        ]
        return lines

    if action in ("error_output", "error"):
        lines.append(
            f"# invalid_action={action!r} — the node shows the failing rows on its "
            "error output; the frame it passes on is the valid ones."
        )
    lines.append(f"{out} = {src}.loc[~{invalid}].reset_index(drop=True)")
    return lines


# step name -> the renderer that writes it as plain pandas, or None when that
# particular config isn't reducible (an unsupported strategy, a rule the node
# rejects), in which case the export hands the whole pipeline back to
# _run_pipeline so it raises the node's own error.
_CLEANING_INLINE_STEPS: Dict[str, Callable[[dict, str, str, str], Optional[List[str]]]] = {
    "duplicates": _cleaning_duplicates_lines,
    "missing_values": _cleaning_missing_values_lines,
    "text_clean": _cleaning_text_clean_lines,
    "column_names": _cleaning_column_names_lines,
    "outliers": _cleaning_outliers_lines,
    "value_mapping": _cleaning_value_mapping_lines,
    "validation": _cleaning_validation_lines,
}


def _cleaning_inline_lines(
    params: dict, in_var: str, out_var: str, stem: str
) -> Optional[List[str]]:
    """
    The enabled steps as plain pandas — each written the way a person would
    write that one option by hand — or None when any of them isn't reducible,
    in which case the caller falls back to calling the real _run_pipeline
    with the raw config.

    _run_pipeline is a dispatcher over a config the export already holds:
    which steps run, in which order, with which settings is all settled
    here, so an exported script has no use for the loop, the enabled-flag
    coercion, or the six handlers the configured node never reaches. An
    empty list (every step disabled) is a valid answer, and not the same
    as None.
    """
    steps = _cleaning_enabled_steps(params)
    lines: List[str] = []
    source = in_var
    for name, cfg in steps:
        render = _CLEANING_INLINE_STEPS.get(name)
        if render is None:
            return None
        rendered = render(cfg, source, out_var, f"{stem}_")
        if rendered is None:
            return None
        lines += rendered
        source = out_var
    return lines


def _schema_editor_ops(params: dict) -> Optional[List[dict]]:
    """
    This node's ops, normalized and put in execution order — everything
    execute_schema_editor decides before it reaches a handler, decided here
    instead. None when that isn't safely possible (a schema_version the node
    rejects, an unparseable pipeline, an op with no name), so the caller
    falls back to the real entry point and the export raises the node's own
    error.

    _normalize_op and _order_ops are pure functions of the op list, so
    running them at export time gives byte-for-byte what the node would
    have computed at runtime.
    """
    if params.get("schema_version", _SCHEMA_VERSION) != _SCHEMA_VERSION:
        return None
    try:
        ops = _resolve_schema_ops(params)
    except Exception:
        return None
    if not isinstance(ops, list):
        return None
    if not ops:
        # Resolution succeeded and there is simply nothing to do — not the
        # same as failing to resolve, and no reason to embed a module for it.
        return []
    if not all(isinstance(op, dict) and op.get("op") for op in ops):
        return None
    try:
        return _schema_order_ops([_schema_normalize_op(op) for op in ops])
    except Exception:
        return None


def _schema_missing_columns_guard(
    columns: Sequence[str], frame: str, prefix: str, context: str
) -> List[str]:
    """
    _require_columns, for the ops where pandas would NOT complain on its own.
    Only emitted for a strict op: everywhere else the node's default is to
    let a missing column through, and where pandas does raise (df[[...]],
    drop(errors="raise")) its own message says the same thing.
    """
    missing = f"{prefix}missing"
    return [
        f"{missing} = [c for c in {_py_list(columns)} if c not in {frame}.columns]",
        f"if {missing}:",
        f'    raise ValueError(f"{context}: column(s) not found: {{{missing}}}")',
    ]


def _schema_rename_lines(op: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    mapping = op.get("mapping") or {}
    if not mapping:
        return []
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
        return None
    targets = list(mapping.values())
    if len(targets) != len(set(targets)):
        # The node raises for duplicate target names; let it.
        return None

    lines: List[str] = []
    if _schema_strict(op):
        lines += _schema_missing_columns_guard(list(mapping.keys()), src, prefix, "rename")
    # df.rename() would quietly produce two columns of the same name; the
    # node refuses instead, and silence is not worth inlining away.
    collisions = [t for t in targets if t not in mapping]
    if collisions:
        existing = f"{prefix}existing"
        lines += [
            f"{existing} = [c for c in {_py_list(collisions)} if c in {src}.columns]",
            f"if {existing}:",
            f'    raise ValueError(f"rename: target name(s) already exist: {{{existing}}}")',
        ]
    lines.append(f"{out} = {src}.rename(columns={_py_dict(mapping)})")
    return lines


def _schema_drop_lines(op: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    columns = op.get("columns") or []
    if not columns:
        return []
    mode = op.get("mode") or "drop"
    if mode == "keep":
        lines: List[str] = []
        if _schema_strict(op):
            lines += _schema_missing_columns_guard(columns, src, prefix, "keep")
        kept = f"{prefix}kept"
        lines += [
            f"{kept} = [c for c in {src}.columns if c in {_py_list(columns)}]",
            f"if not {kept}:",
            '    raise ValueError("keep: none of the selected columns exist")',
            f"{out} = {src}[{kept}]",
        ]
        return lines
    if mode != "drop":
        # The node raises for an unknown mode; let it.
        return None
    errors = "raise" if _schema_strict(op) else "ignore"
    return [
        f"{out} = {src}.drop(columns={_py_list(columns)}, errors={_py(errors)})"
    ]


def _schema_duplicate_lines(op: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    copies = op.get("copies") or []
    if not copies:
        return []
    pairs: List[Tuple[str, str]] = []
    targets: List[str] = []
    for item in copies:
        if not isinstance(item, dict):
            continue
        source = item.get("source")
        target = item.get("target")
        if not source or not target:
            continue
        if target in targets:
            # The node raises for a repeated target name; let it.
            return None
        targets.append(str(target))
        pairs.append((str(source), str(target)))
    if not pairs:
        return [f"{out} = {src}.copy()"]

    lines: List[str] = []
    if _schema_strict(op):
        lines += _schema_missing_columns_guard(
            [s for s, _ in pairs], src, prefix, "duplicate"
        )
    # Assigning over a column that already exists would replace it silently.
    existing = f"{prefix}existing"
    lines += [
        f"{existing} = [c for c in {_py_list(targets)} if c in {src}.columns]",
        f"if {existing}:",
        f'    raise ValueError(f"duplicate: target(s) already exist: {{{existing}}}")',
        f"{out} = {src}.copy()",
    ]
    lines += [f"{out}[{_py(target)}] = {out}[{_py(source)}]" for source, target in pairs]
    return lines


def _schema_reorder_lines(op: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    columns = [str(c) for c in (op.get("columns") or [])]
    if not columns:
        return []
    if _schema_strict(op):
        return [f"{out} = {src}[{_py_list(columns)}]"]
    kept = f"{prefix}ordered"
    return [
        f"{kept} = [c for c in {_py_list(columns)} if c in {src}.columns]",
        f"{out} = {src}[{kept} + [c for c in {src}.columns if c not in {kept}]]",
    ]


def _schema_sort_lines(op: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    by = [str(c) for c in (op.get("by") or [])]
    if not by:
        return []
    ascending = op.get("ascending")
    if ascending is None:
        ascending = [True] * len(by)
    ascending = list(ascending)
    if len(ascending) != len(by):
        # The node raises for a length mismatch; let it.
        return None
    kind = "mergesort" if _schema_coerce_bool(op.get("stable_sort"), default=True) else "quicksort"

    call = (
        f"{out} = {src}.sort_values(by={_py_list(by)}, "
        f"ascending={_py_list(bool(a) for a in ascending)}, kind={_py(kind)})"
    )
    limit = op.get("limit")
    if limit is not None:
        try:
            rows = int(limit)
        except (TypeError, ValueError):
            # The node raises "sort: limit must be an integer"; let it.
            return None
        if rows > 0:
            call += f".head({rows})"
    return [call + ".reset_index(drop=True)"]


_SCHEMA_RANK_METHODS = ("dense", "min", "max", "average", "first")


def _schema_rank_lines(op: dict, src: str, out: str, prefix: str) -> Optional[List[str]]:
    ranks = op.get("ranks") or []
    if not ranks:
        return []
    strict = _schema_strict(op)
    stable = _schema_coerce_bool(op.get("stable_sort"), default=True)

    lines = [f"{out} = {src}.copy()"]
    for spec in ranks:
        if not isinstance(spec, dict):
            continue
        column = spec.get("column")
        if not column:
            continue
        column = str(column)
        output_column = (spec.get("output_column") or "").strip() or f"rank_{column}"
        method = str(spec.get("method") or "dense").strip().lower()
        if method not in _SCHEMA_RANK_METHODS:
            # The node raises for an unsupported method; let it.
            return None
        partition_by = [str(c) for c in (spec.get("partition_by") or [])]

        if strict:
            lines += _schema_missing_columns_guard(
                partition_by + [column], out, prefix, "rank"
            )
        if partition_by:
            if stable:
                lines.append(
                    f"{out} = {out}.sort_values(by={_py_list(partition_by + [column])}, "
                    'kind="mergesort")'
                )
            lines.append(
                f"{out}[{_py(output_column)}] = {out}.groupby({_py_list(partition_by)}, "
                f"sort=False)[{_py(column)}].rank(method={_py(method)}, ascending=True)"
            )
        else:
            if stable:
                lines.append(f'{out} = {out}.sort_values(by={_py_list([column])}, kind="mergesort")')
            lines.append(
                f"{out}[{_py(output_column)}] = {out}[{_py(column)}]"
                f".rank(method={_py(method)}, ascending=True)"
            )
    return lines


# op name -> the renderer that writes it as plain pandas. add_rows, cast and
# calculate are deliberately absent: the first two convert values according to
# each column's runtime dtype, the last parses and safety-checks a
# user-written expression. All three keep the node's own handler (see
# _SCHEMA_EDITOR_HANDLER_OPS).
_SCHEMA_EDITOR_INLINE_OPS: Dict[str, Callable[[dict, str, str, str], Optional[List[str]]]] = {
    "rename": _schema_rename_lines,
    "drop": _schema_drop_lines,
    "duplicate": _schema_duplicate_lines,
    "reorder": _schema_reorder_lines,
    "sort": _schema_sort_lines,
    "rank": _schema_rank_lines,
}

_SCHEMA_EDITOR_HANDLER_OPS = frozenset({"add_rows", "cast", "calculate"})


def _schema_editor_plan(
    params: dict, in_var: str, out_var: str, stem: str
) -> Optional[Tuple[List[str], FrozenSet[str]]]:
    """
    (emitted lines, the op names whose handler source still has to travel) —
    or None when this node isn't reducible and the raw config goes to the
    real execute_schema_editor.

    Resolving the pipeline, checking the schema version, ordering the ops and
    canonicalizing each one's alias fields are all settled at export time, so
    none of that machinery travels. Six of the nine ops are then plain
    pandas; add_rows, cast and calculate keep the node's own handler because what they
    do depends on the data, not the config.
    """
    ops = _schema_editor_ops(params)
    if ops is None:
        return None

    lines: List[str] = []
    handlers: set = set()
    source = in_var
    for op in ops:
        name = str(op.get("op"))
        render = _SCHEMA_EDITOR_INLINE_OPS.get(name)
        if render is not None:
            rendered = render(op, source, out_var, f"{stem}_")
            if rendered is None:
                return None
            if rendered:
                lines += rendered
                source = out_var
            continue
        if name in _SCHEMA_EDITOR_HANDLER_OPS:
            lines.append(f"{out_var} = _apply_{name}({source}, {_py(op)})")
            handlers.add(name)
            source = out_var
            continue
        return None

    return lines, frozenset(handlers)


def _aggregation_named_aggs(params: dict) -> Optional[Dict[str, Tuple[str, str]]]:
    """
    {output name: (column, canonical op)} for the configured rules, resolved
    the way _build_named_aggs resolves them — same op canonicalization
    ("avg" -> "mean") and same suffixing of a repeated output name. None when
    the node would raise instead (a rule with no column, an operation it
    doesn't support, or no usable rules at all).
    """
    rules = pick(params, "aggregation_rules", "aggregationRules", default=[])
    if not isinstance(rules, list):
        return None

    named: Dict[str, Tuple[str, str]] = {}
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        column = rule.get("column")
        if not column:
            return None
        try:
            op = _agg_normalize_op(rule.get("operation"))
        except ValueError:
            return None
        raw_name = pick(rule, "output_column", "outputColumn")
        name = str(raw_name).strip() if raw_name else f"{column}_{op}"
        base, suffix = name, 0
        while name in named:
            suffix += 1
            name = f"{base}_{suffix}"
        named[name] = (str(column), op)

    return named or None


def _aggregation_named_agg_lines(named: Dict[str, Tuple[str, str]], indent: str = "") -> List[str]:
    lines = [f"{indent}.agg(**{{"]
    lines += [
        f"{indent}    {_py(name)}: pd.NamedAgg(column={_py(column)}, aggfunc={_py(op)}),"
        for name, (column, op) in named.items()
    ]
    lines.append(f"{indent}}})")
    return lines


def _aggregation_custom_expression_lines(
    params: dict, src: str, out: str
) -> Optional[Tuple[List[str], str]]:
    """
    (lines, the variable the aggregation should read from) for the calculated
    columns configured on this node. df.eval with engine="numexpr" is the
    whole of _eval_custom_expression, so the expression travels as itself.
    """
    rows = pick(params, "custom_expressions", "customExpressions", default=[])
    if not rows:
        return [], src
    if not isinstance(rows, list):
        # The node raises "custom_expressions must be a list."; let it.
        return None

    assignments: List[Tuple[str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        column = pick(row, "output_column", "outputColumn")
        expression = (row.get("expression") or "").strip()
        if not column or not expression:
            continue
        assignments.append((str(column), expression))
    if not assignments:
        return [], src

    lines = [f"{out} = {src}.copy()"]
    lines += [
        f"{out}[{_py(column)}] = {out}.eval({_py(expression)}, engine=\"numexpr\")"
        for column, expression in assignments
    ]
    return lines, out


def _aggregation_group_by(params: dict) -> Optional[List[str]]:
    group_by = pick(params, "group_by", "groupBy", default=[])
    if isinstance(group_by, str):
        return [group_by] if group_by.strip() else []
    if group_by is None:
        return []
    if not isinstance(group_by, (list, tuple)):
        return None
    return [str(c) for c in group_by]


def _aggregation_groupby_lines(
    params: dict, src: str, out: str
) -> Optional[Tuple[List[str], FrozenSet[str]]]:
    named = _aggregation_named_aggs(params)
    if named is None:
        return None
    group_by = _aggregation_group_by(params)
    if group_by is None:
        return None

    time_column = pick(params, "time_bucket_column", "timeBucketColumn")
    time_bucket = pick(params, "time_bucket", "timeBucket")
    if time_bucket and not time_column:
        # "time_bucket requires time_bucket_column" — the node's error.
        return None

    if time_column and time_bucket:
        freq = _AGG_TIME_FREQ.get(str(time_bucket).strip().lower())
        if not freq:
            # "Unsupported time_bucket" — the node's error.
            return None
        time_column = str(time_column)
        keys = [c for c in group_by if c != time_column]
        grouper = f"pd.Grouper(key={_py(time_column)}, freq={_py(freq)})"
        # _validate_time_bucket_column decides from the column's runtime
        # dtype, and without it a non-date column silently becomes all-NaT
        # buckets rather than saying so.
        group_keys = ", ".join([_py(c) for c in keys] + [grouper])
        lines = [
            f"{out} = {src}.copy()",
            f"_validate_time_bucket_column({out}, {_py(time_column)})",
            f'{out}[{_py(time_column)}] = pd.to_datetime({out}[{_py(time_column)}], errors="coerce")',
            f"{out} = ({out}.groupby([{group_keys}], dropna=False)",
        ]
        lines += _aggregation_named_agg_lines(named, indent="    ")
        lines.append("    .reset_index())")
        return lines, frozenset({"time_bucket"})

    if not group_by:
        # "Provide at least one group_by column, or use pivot mode / time
        # bucketing." — the node's error.
        return None

    lines = [f"{out} = ({src}.groupby({_py_list(group_by)}, dropna=False)"]
    lines += _aggregation_named_agg_lines(named, indent="    ")
    lines.append("    .reset_index())")
    return lines, frozenset()


_AGG_PIVOT_KEYS = (
    "pivot_rows", "pivotRows", "pivot_index", "pivotIndex",
    "pivot_columns", "pivotColumns", "pivot_values", "pivotValues",
    "pivot_aggfunc", "pivotAggfunc",
)


def _aggregation_pivot_lines(
    params: dict, src: str, out: str, stem: str
) -> Optional[Tuple[List[str], FrozenSet[str]]]:
    """
    Pivot keeps _run_pivot. Unlike the groupby path its shape is decided by
    the data — pd.pivot_table's column layout depends on the values actually
    present, and _flatten_columns then names and de-duplicates whatever came
    out — so there is no fixed pandas expression to write instead.
    """
    pivot_params = {k: params[k] for k in _AGG_PIVOT_KEYS if k in params}
    return (
        [
            f"{stem}_pivot_params = {_py(pivot_params)}",
            f"{out} = _run_pivot({src}, {stem}_pivot_params)",
        ],
        frozenset({"pivot"}),
    )


def _aggregation_post_process_lines(params: dict, out: str) -> Optional[List[str]]:
    """
    _post_process: the query / sort / limit that run after the aggregation,
    all three known here. The trailing reset_index is only worth writing when
    one of them actually ran — a groupby or pivot result already carries a
    fresh RangeIndex.
    """
    calls: List[str] = []

    expression = pick(params, "post_aggregation_filter", "postAggregationFilter")
    if expression and str(expression).strip():
        calls.append(f".query({_py(str(expression).strip())}, engine=\"numexpr\")")

    sort_column = pick(params, "sort_column", "sortColumn")
    if sort_column and str(sort_column).strip():
        ascending = not truthy(pick(params, "sort_descending", "sortDescending", default=False))
        calls.append(
            f".sort_values(by={_py(str(sort_column).strip())}, ascending={ascending!r})"
        )

    limit = pick(params, "limit_rows", "limitRows")
    if limit is not None and str(limit).strip() != "":
        try:
            rows = int(limit)
        except (TypeError, ValueError):
            # "limit_rows must be an integer." — the node's error.
            return None
        if rows > 0:
            calls.append(f".head({rows})")

    if not calls:
        return []
    return [f"{out} = {out}" + "".join(calls) + ".reset_index(drop=True)"]


def _aggregation_plan(
    params: dict, in_var: str, out_var: str, stem: str
) -> Optional[Tuple[List[str], FrozenSet[str]]]:
    """
    (emitted lines, the helper groups they call) for this aggregation, or
    None when the node would raise and the raw config should go to the real
    run_aggregation instead.

    Everything aggregate_dataframe decides from the form — which mode, which
    rules under which names, which time frequency, what to do afterwards — is
    settled here, so a plain grouped aggregation carries no source at all.
    Pivot mode keeps _run_pivot, and time bucketing keeps the one check that
    reads the column's dtype.
    """
    expressions = _aggregation_custom_expression_lines(params, in_var, out_var)
    if expressions is None:
        return None
    lines, source = expressions

    if _agg_is_pivot_mode(params):
        aggregated = _aggregation_pivot_lines(params, source, out_var, stem)
    else:
        aggregated = _aggregation_groupby_lines(params, source, out_var)
    if aggregated is None:
        return None
    lines += aggregated[0]
    groups = set(aggregated[1])

    post = _aggregation_post_process_lines(params, out_var)
    if post is None:
        return None
    lines += post

    return lines, frozenset(groups)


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
    model_task_type: Optional[str] = None,
    var_names: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], Optional[FrozenSet[str]]]:
    """
    Which embedded_helpers.py block (if any) this step's own emitted lines
    actually call, and — for modular types (aggregation, filter, cleaning,
    schema_editor)
    — which step/op/comparison names within it. (None, None) means the step is fully
    self-contained (nothing configured, or reducible to plain pandas/sklearn
    calls), so generate.py shouldn't drag in that block's verbatim source
    (or the imports only its internals need) for a node that never calls
    it. A selector of None (with a real key) means "the full block" — used
    when narrowing isn't safely possible. Single source of truth, used both
    to decide what code emit_step writes and what generate.py embeds for it.
    """
    if ntype == "filter":
        if not parse_filter_conditions(params):
            return (None, None)
        selector = _filter_helper_selector(params)
        if selector is not None and not selector:
            # Every condition reduced to plain pandas.
            return (None, None)
        return ("filter", selector)
    if ntype == "cleaning":
        if _cleaning_inline_lines(params, "_in", "_out", "_c") is not None:
            # Every enabled step reduced to plain pandas — no dispatcher, no
            # handlers. (Run with throwaway variable names: only whether it
            # reduces matters here, not what it reduces to.)
            return (None, None)
        steps = _cleaning_active_steps(params)
        return ("cleaning", steps) if steps else (None, None)
    if ntype == "schema_editor":
        plan = _schema_editor_plan(params, "_in", "_out", "_s")
        if plan is None:
            # Not reducible — full block, raw params passed through, so the
            # exported script raises the same error the live node would.
            return "schema_editor", None
        handlers = plan[1]
        return ("schema_editor", handlers) if handlers else (None, None)
    if ntype == "merge":
        return (None, None) if _simple_merge_spec(params) is not None else ("merge", None)
    if ntype == "aggregation":
        plan = _aggregation_plan(params, "_in", "_out", "_a")
        if plan is None:
            return "aggregation", None
        groups = plan[1]
        return ("aggregation", groups) if groups else (None, None)
    if ntype == "split_data":
        return (None, None) if _simple_split_data_spec(params) is not None else ("split_data", None)
    if ntype == "feature_select":
        # The schema is read off the form; only an "auto" task type and the
        # column lists need the frame, and both are plain pandas.
        return (None, None) if _feature_select_plan(params, "_in", "_out", "_f") else ("feature_select", None)
    if ntype == "feature_rank":
        # Without a model-producing node in this export there is nothing to
        # read importances from, so the step stays a placeholder.
        if not model_stem:
            return (None, None)
        # Which importance, how many rows, what rounding — all form fields, so
        # the ranking is written out and nothing has to travel with it.
        if _feature_rank_plan(params, "_in", "_out", "_r", "_m") is not None:
            return (None, None)
        return "feature_rank", None
    if ntype == "evaluation":
        # Needs all three: the model, the fitted preprocessor to transform the
        # holdout with, and the holdout rows themselves.
        usable = bool(model_stem and prep_stem and holdout_stem)
        if not usable:
            return (None, None)
        # The scoring this node performed is written out; what stays is the
        # LightGBM probability-shape layer, which is an algorithm rather than
        # a setting — and a regression model never reaches it.
        if _evaluation_plan(
            params, "_in", "_out", "_e",
            task_type=model_task_type, model_stem="_m", prep_stem="_p", holdout_stem="_h",
        ) is not None:
            return (
                ("evaluation", frozenset({"scoring"}))
                if model_task_type == "classification" else (None, None)
            )
        # The task type isn't settled by a Train node in this export, so both
        # halves of the comparison would have to travel.
        return "evaluation", None
    if ntype == "predict":
        # Needs a model and rows to score. The preprocessor is optional — the
        # node only reaches for it when the frame lacks the model's feature
        # columns, and raises the same error as the live node if it's absent.
        usable = bool(model_stem and data_var)
        if not usable:
            return (None, None)
        # The scoring this node performed is written out; a classifier keeps
        # the LightGBM probability-shape layer, which is an algorithm rather
        # than a setting, and a regression model never reaches it.
        if model_task_type == "regression":
            return (None, None)
        if model_task_type == "classification":
            return "predict", frozenset({"scoring"})
        # The task type isn't settled by a Train node in this export.
        return "predict", None
    if ntype == "preprocess":
        # The same expression emit_step will render, so both agree on
        # whether this node can be written out at all.
        plan = _preprocess_plan(
            params, "_in", "_out", "_p", _ml_config_expr(params, var_names or {}),
        )
        if plan is not None:
            # The transformations this node was configured with are written
            # out; only a label encoder is not something sklearn ships.
            return ("preprocess", plan[1]) if plan[1] else (None, None)
        # Univariate selection is logic rather than a setting, so that one
        # configuration keeps the real entry point — and needs all of it.
        return "preprocess", None
    if ntype == "condition_router":
        # The column, aggregate, operator and compared value are all form
        # fields, and the aggregate settles the value's type too.
        return (
            (None, None) if _condition_router_plan(params, "_in", "_out", "_r")
            else ("condition_router", None)
        )
    if ntype == "train":
        # Every hyperparameter is a form field, so the estimator is written out
        # with its actual arguments. Whether early stopping applies needs a
        # Split Data holdout too, which emit_plan resolves.
        return (None, None) if _train_task_type(params) else ("train", None)
    if ntype == "clustering":
        # The algorithm and all of its parameters are form fields, so the
        # estimator is written out with its actual arguments.
        return (
            (None, None) if _clustering_plan(params, "_in", "_out", "_c") is not None
            else ("clustering", None)
        )
    if ntype in {
        "fuzzy_join",
        "train", "rest_api", "text_loader",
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
    model_task_type: Optional[str] = None,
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
        # One mask expression per condition, ANDed — the pipeline config, the
        # operator aliasing and the supported-operator check are all settled
        # at export time. A text comparison is a single pandas call and is
        # written out; equals and the ordered comparisons pick their
        # comparison from the column's dtype at runtime, so they keep the
        # node's own dtype-aware function rather than a hand-rolled
        # df.loc[...] that would quietly compare "18" to 18 as text.
        inline = _filter_inline_lines(params, IN, OUT, STEM)
        if inline is None:
            # A condition this emitter can't reduce (an unsupported operator,
            # an ordered comparison with no value). Hand the raw config to the
            # real apply_filter_pipeline so the export fails exactly as the
            # node does.
            conditions = parse_filter_conditions(params)
            lines.append(f"{STEM}_filter_conditions = {_py(conditions)}")
            lines.append(f"{OUT} = apply_filter_pipeline({IN}, {STEM}_filter_conditions)")
        elif inline:
            lines += inline
        else:
            lines.append(f"{OUT} = {IN}  # No filter conditions configured")
    elif ntype == "cleaning":
        # Each enabled step, written out as the plain pandas that step means
        # — the pipeline config, the enabled flags and the dispatch order are
        # all settled at export time, so none of _run_pipeline's machinery
        # (or the handlers for the steps this node leaves off) has to travel
        # with the script.
        inline = _cleaning_inline_lines(params, IN, OUT, STEM)
        if inline is None:
            # A step this emitter can't reduce (an unsupported strategy, a
            # rule the node rejects). Hand the raw config to the real
            # _run_pipeline (embedded helper block) so the export behaves —
            # and fails — exactly as the node does.
            pipeline = pick(params, "cleaning_pipeline", "cleaningPipeline", default=[]) or []
            lines.append(f"{STEM}_cleaning_pipeline = {_py(pipeline)}")
            lines.append(f"{OUT}, {STEM}_cleaning_extra = _run_pipeline({IN}, {STEM}_cleaning_pipeline)")
        elif inline:
            lines += inline
        else:
            lines.append(f"{OUT} = {IN}  # No cleaning steps enabled")
    elif ntype == "aggregation":
        # Calculated columns, then the aggregation, then the query/sort/limit
        # that follow it — which mode runs, under which output names, with
        # which time frequency, is all settled at export time, so a grouped
        # aggregation is written out as the pandas it means. Pivot mode keeps
        # _run_pivot (its column layout comes from the data, not the config)
        # and time bucketing keeps the one check that reads the column's
        # dtype.
        plan = _aggregation_plan(params, IN, OUT, STEM)
        if plan is None:
            # A config the node rejects — hand the raw params to the real
            # run_aggregation so the export raises the node's own error.
            agg_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
            lines.append(f"{STEM}_aggregation_params = {_py(agg_params)}")
            lines.append(f"{OUT} = run_aggregation({IN}, {STEM}_aggregation_params)")
        else:
            lines += plan[0]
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
        # Each op, written out as the pandas that op means, in EXECUTION_ORDER
        # — resolving the pipeline, checking the schema version, ordering the
        # ops and canonicalizing their alias fields are all settled here, so
        # none of execute_schema_editor's dispatch travels. cast and calculate
        # are the exceptions: what they do depends on the data (a dtype
        # conversion, a parsed expression), so they keep the node's own
        # handler.
        schema_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        plan = _schema_editor_plan(schema_params, IN, OUT, STEM)
        if plan is None:
            # Not reducible — pass the raw params through the full embedded
            # block so the export raises the same error live would.
            lines.append(f"{STEM}_schema_form_data = {_py(schema_params)}")
            lines.append(f"{OUT} = execute_schema_editor({IN}, {STEM}_schema_form_data)")
        elif plan[0]:
            lines += plan[0]
        else:
            lines.append(f"{OUT} = {IN}  # No schema edits configured")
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
        # The aggregate that produces the left-hand value, and the comparison
        # against it, written out. A flat, linear script export can't skip
        # either branch's downstream code the way the live workflow runner
        # does, so this only reports which branch would have been taken; both
        # branches' node code below still runs unconditionally.
        inline = _condition_router_plan(params, IN, OUT, STEM)
        if inline is None:
            # No column, or an aggregate/operator the node rejects — hand the
            # raw config to the real resolve_column_value / evaluate_condition
            # so the export raises the node's own error.
            router_form_data = {
                "column": pick(params, "column", "filter_column", "filterColumn"),
                "aggregate": pick(params, "aggregate", "agg", default="first"),
            }
            operator = pick(
                params, "operator", "filter_operator", "filterOperator", default=">=",
            )
            threshold = pick(
                params, "threshold", "value", "filter_value", "filterValue",
                "right_value", "rightValue",
            )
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
        else:
            lines += inline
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
        # The modeling schema, written out. This node transforms nothing — it
        # names the target, the features, the passthrough and ignored columns,
        # and the task type — and all of that comes off the form, so it is
        # settled here. What is left reads the frame: which of those columns
        # are actually present, and, for a task type left on "auto", what the
        # target's own values look like. (ir.py resolves the ancestor
        # ml_config at export time; the live node walks parent NodeItems.)
        inline = _feature_select_plan(params, IN, OUT, STEM)
        if inline is None:
            # No target anywhere, or a feature_columns field that isn't a
            # list — hand the raw config to the real run_feature_schema so the
            # export raises the node's own error.
            schema_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
            lines += [
                f"{STEM}_schema_form_data = {_py(schema_params)}",
                f"{STEM}_ml_config = run_feature_schema(",
                f"    {IN}, {STEM}_schema_form_data,",
                f"    upstream_target={_py(params.get('_upstream_target') or None)},",
                f"    upstream_task_type={_py(params.get('_upstream_task_type') or None)},",
                ")",
                f"{OUT} = {IN}  # schema node: validates and describes, no row transform",
                f"print('target:', {STEM}_ml_config['target_column'], "
                f"'| task:', {STEM}_ml_config['task_type'], "
                f"'| features:', {STEM}_ml_config['n_selected'], 'of', {STEM}_ml_config['n_candidates'])",
            ]
        else:
            lines += inline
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
        # The clustering this node performed: the estimator constructed with
        # the parameters it was given, fitted on the numeric columns it was
        # pointed at. The live node also renders a PCA preview for the editor
        # canvas; the labelled dataframe is what the pipeline carries forward,
        # so add a Scatter Plot node downstream if you want the picture.
        inline = _clustering_plan(params, IN, OUT, STEM)
        if inline is None:
            # A configuration the node refuses — let run_clustering say so.
            cluster_params = _clustering_form_data(params)
            upstream = params.get("_upstream_features") or None
            lines += [
                f"{STEM}_clustering_form_data = {_py(cluster_params)}",
                f"{STEM}_upstream_features = {_py(upstream)}",
                f"{OUT}, {STEM}_cluster_config, {STEM}_cluster_metrics = run_clustering(",
                f"    {IN}, {STEM}_clustering_form_data,"
                f" upstream_features={STEM}_upstream_features,",
                ")",
                f"print('clusters:', {STEM}_cluster_metrics['n_clusters'], "
                f"'| sizes:', {STEM}_cluster_metrics['cluster_sizes'], "
                f"'| silhouette:', {STEM}_cluster_metrics['silhouette_score'])",
            ]
        else:
            lines += inline
    elif ntype == "preprocess":
        # The transformations this node was configured with, written out: the
        # scaler it was given, the encoder each categorical column was given,
        # and the target encoding — built and fitted here rather than through
        # a generic pipeline builder. The fitted objects stay in scope because
        # the downstream Evaluate / Predict steps need them to transform new
        # rows the same way.
        ml_config_expr = _ml_config_expr(params, var_names or {})
        plan = _preprocess_plan(params, IN, OUT, STEM, ml_config_expr)
        if plan is None:
            # Univariate selection is logic, not a setting — pass the raw
            # config to the real run_fit_preprocess.
            pre_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
            lines += [
                f"{STEM}_preprocess_form_data = {_py(pre_params)}",
                f"{OUT}, {STEM}_preprocessor = run_fit_preprocess(",
                f"    {IN}, {STEM}_preprocess_form_data, {ml_config_expr},",
                ")",
                f"{STEM}_ml_config = {STEM}_preprocessor['ml_config']",
                f"print('encoded features:', {STEM}_preprocessor['config']['n_output_features'], "
                f"'| rows:', {STEM}_preprocessor['config']['n_rows'], "
                f"'| task:', {STEM}_preprocessor['config']['task_type'])",
            ]
        else:
            lines += plan[0]
    elif ntype == "train":
        # The model this node fitted: the estimator constructed with the
        # hyperparameters it was given, and fitted on the columns the upstream
        # schema selected. Early stopping evaluates on the Split Data holdout
        # and never fits on it — ir.py records whose holdout that is.
        valid_hid = pick(params, "_valid_html_id")
        valid_var = (var_names or {}).get(valid_hid) if valid_hid else None
        valid_expr = f"{_stem_of(valid_var)}_test_df" if valid_var else "None"
        inline = _train_plan(
            params, IN, OUT, STEM,
            _ml_config_expr(params, var_names or {}), valid_expr,
        )
        if inline is None:
            # No usable task type on the form — hand the raw config to the real
            # run_train so the export raises the node's own error.
            train_params = {
                k: v for k, v in params.items()
                if not str(k).startswith("_")
                and k not in ("preprocessor_file_id", "preprocessorFileId")
            }
            lines += [
                f"{STEM}_train_form_data = {_py(train_params)}",
                f"{STEM}_model, {STEM}_train_config, {STEM}_training_metrics = run_train(",
                f"    {IN}, {STEM}_train_form_data, {_ml_config_expr(params, var_names or {})},",
                f"    valid_df={valid_expr},",
                ")",
                f"{OUT} = {IN}",
                f"print('trained:', {STEM}_train_config['task_type'], "
                f"'| features:', len({STEM}_train_config['feature_names']), "
                f"'| rows:', len({IN}))",
            ]
        else:
            lines += inline
    elif ntype == "feature_rank" and model_stem:
        # The importance ranking this node produced. The live node loads a
        # booster out of a Wagtail Document; here the Train step's fitted
        # estimator is already in scope, and .booster_ is the same object.
        inline = _feature_rank_plan(params, IN, OUT, STEM, model_stem)
        if inline is None:
            # A top_n or precision the node rejects — let run_feature_rank say so.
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
                f"{OUT} = {IN}",
                f"{STEM}_importance_df = pd.DataFrame({STEM}_feature_importance)",
                f"print('feature importance by', {STEM}_rank_config['importance_type'], "
                f"'-', {STEM}_rank_config['n_features_shown'], 'of', "
                f"{STEM}_rank_config['n_features'], 'features')",
                f"print({STEM}_importance_df.head({STEM}_rank_config['top_n']))",
            ]
        else:
            lines += inline
    elif ntype == "evaluation" and model_stem and prep_stem and holdout_stem:
        # The holdout scoring this node performed: the raw holdout rows put
        # through the SAME fitted preprocessor — transform only, never refit —
        # aligned to the model's feature columns, and scored. The averaging
        # mode and the decision threshold are form fields and are baked in.
        inline = _evaluation_plan(
            params, IN, OUT, STEM,
            task_type=model_task_type,
            model_stem=model_stem, prep_stem=prep_stem, holdout_stem=holdout_stem,
        )
        if inline is None:
            # The task type isn't settled here, so the raw config goes to the
            # real run_evaluation and it decides at runtime.
            eval_params = {
                k: v for k, v in params.items()
                if not str(k).startswith("_")
                and k not in ("model_node_item_id", "modelNodeItemId",
                              "model_source_html_id", "modelSourceHtmlId")
            }
            lines += [
                f"{STEM}_eval_form_data = {_py(eval_params)}",
                f"{STEM}_metrics, {STEM}_eval_config = run_evaluation(",
                f"    {holdout_stem}_test_df, {model_stem}_model.booster_,",
                f"    {STEM}_eval_form_data, {model_stem}_train_config,"
                f" {prep_stem}_preprocessor,",
                ")",
                f"{OUT} = {IN}",
                f"{STEM}_model = {model_stem}_model",
                f"{STEM}_train_config = {model_stem}_train_config",
                f"print('holdout metrics (' + str({STEM}_eval_config['n_samples']) + ' rows):')",
                f"for _k, _v in {STEM}_metrics.items():",
                "    print('   ', _k, '=', _v)",
            ]
        else:
            lines += inline
    elif ntype == "predict" and model_stem and _predict_data_var(params, incoming, var_names, model_stem):
        # run_predict (embedded helper block) mirrors
        # _prepare_inference_dataframe + execute_predict. Whether the rows need
        # the preprocessor stays a runtime decision, as in the node: a frame
        # that already carries the model's feature columns is scored as-is.
        data_var = _predict_data_var(params, incoming, var_names, model_stem)
        prep_expr = f"{prep_stem}_preprocessor" if prep_stem else "None"
        # Whether the rows need the preprocessor stays a runtime decision, as
        # in the node: a frame that already carries the model's feature columns
        # is scored as-is. The decision threshold is a form field, baked in.
        inline = _predict_plan(
            params, OUT, STEM,
            task_type=model_task_type, model_stem=model_stem,
            data_var=data_var, prep_expr=prep_expr,
        )
        if inline is None:
            # The task type isn't settled here, so the raw config goes to the
            # real run_predict and it decides at runtime.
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
            lines += [
                f"{STEM}_predict_form_data = {_py(predict_params)}",
                f"{OUT}, {STEM}_predict_config, {STEM}_predict_stats = run_predict(",
                f"    {data_var}, {model_stem}_model.booster_,",
                f"    {STEM}_predict_form_data, {model_stem}_train_config, {prep_expr},",
                ")",
                f"print('scored', {STEM}_predict_config['n_rows_scored'], 'rows ->',"
                f" {STEM}_predict_config['prediction_column'], '|', {STEM}_predict_stats)",
            ]
        else:
            lines += inline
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
    # Which task type each Train node in this export was configured with,
    # keyed by the variable stem a downstream step resolves it to. Lets an
    # evaluation step carry only the half of its block that can run.
    train_task_types: Dict[str, str] = {}
    for nid in ir["order"]:
        node = node_by_id.get(nid)
        if not node or normalize_type(node.get("type", "")) != "train":
            continue
        task_type = _train_task_type(parameters.get(nid, {}))
        if task_type:
            train_task_types[_stem_of(var_names.get(nid, ""))] = task_type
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
            # ...and it re-exposes {stem}_train_config verbatim, so a predict
            # wired to this evaluation reads the same settled task type.
            inherited = train_task_types.get(model_stem)
            if inherited:
                train_task_types[_stem_of(out_var)] = inherited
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
            model_task_type=train_task_types.get(model_stem),
        )
        if not lines:
            continue
        helper_key, helper_selector = _step_helper_key(
            ntype, step_params,
            model_stem=model_stem,
            prep_stem=prep_stem,
            holdout_stem=holdout_stem,
            data_var=_predict_data_var(step_params, parents, var_names, model_stem),
            model_task_type=train_task_types.get(model_stem),
            var_names=var_names,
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
