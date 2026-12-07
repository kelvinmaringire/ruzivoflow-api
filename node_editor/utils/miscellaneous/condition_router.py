"""
Condition Router — IF / ELSE control-flow for workflows.

Evaluates a column aggregate from the upstream parquet and tags which branch
should run.

formData (snake_case; camelCase aliases accepted):
  - column + aggregate — required dataframe mode (first|any|all|mean|min|max|sum)
  - operator — >, >=, <, <=, ==, != (aliases: gt, gte, lt, lte, eq, ne, ...)
  - threshold / value — comparison value
  - true_branch / false_branch — target NodeItem html_id (string or list);
    must be direct downstream Connection targets of this router in the same workflow
  - node_item_id

response_data:
  - route: "true" | "false"
  - condition_met, metric_value, operator, threshold
  - value_source: "column"
  - column / aggregate
  - active_ports, inactive_ports
  - true_branch / false_branch (resolved html_id lists)
  - inactive_branch_html_ids — used by run_workflow.runner to skip the other path
  - parquet pass-through via inherits_parent_data (no file copy)
  - table preview fields copied from parent when present
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem

logger = logging.getLogger(__name__)

_OPERATOR_ALIASES = {
    "eq": "eq", "==": "eq", "=": "eq", "equal": "eq", "equals": "eq",
    "ne": "ne", "!=": "ne", "<>": "ne", "not_equal": "ne", "not_equals": "ne",
    "gt": "gt", ">": "gt", "greater_than": "gt", "greaterthan": "gt",
    "gte": "gte", ">=": "gte", "ge": "gte",
    "greater_than_or_equal": "gte", "greaterthanorequal": "gte",
    "lt": "lt", "<": "lt", "less_than": "lt", "lessthan": "lt",
    "lte": "lte", "<=": "lte", "le": "lte",
    "less_than_or_equal": "lte", "lessthanorequal": "lte",
    "contains": "contains", "contain": "contains",
}
_SUPPORTED_OPS = frozenset({"eq", "ne", "gt", "gte", "lt", "lte", "contains"})
_AGGREGATES = frozenset({"first", "any", "all", "mean", "min", "max", "sum"})
_THRESHOLD_KEYS = (
    "threshold", "value", "filter_value", "filterValue", "right_value", "rightValue",
)
_EMPTY_STATS = {"rows": 0, "columns": 0, "column_names": []}


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def normalize_router_operator(raw) -> Optional[str]:
    if raw is None:
        return None
    key = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    return _OPERATOR_ALIASES.get(key, key)


def _as_html_id_list(raw) -> List[str]:
    if raw is None or raw is False:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if isinstance(raw, (list, tuple, set)):
        out: List[str] = []
        for item in raw:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                out.append(text)
        return out
    text = str(raw).strip()
    return [text] if text else []


def _try_parse_number(val) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    # Keep booleans out of numeric coercion (True must not become 1.0).
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, np.integer, float, np.floating)):
        return float(val)
    s = str(val).strip()
    if s == "":
        return None
    try:
        n = float(s)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(n) else n


def _is_bool(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _compare_booleans(left: Any, right: Any, op: str) -> bool:
    """Strict bool compare — True == 1 is False (bool subclasses int in Python)."""
    both = _is_bool(left) and _is_bool(right)
    if op == "eq":
        return both and bool(left) == bool(right)
    if op == "ne":
        return not (both and bool(left) == bool(right))
    if not both:
        return False
    lb, rb = bool(left), bool(right)
    if op == "gt":
        return lb > rb
    if op == "gte":
        return lb >= rb
    if op == "lt":
        return lb < rb
    if op == "lte":
        return lb <= rb
    return False


def _apply_ordered_op(left: Any, right: Any, op: str) -> bool:
    if op == "eq":
        return left == right
    if op == "ne":
        return left != right
    if op == "gt":
        return left > right
    if op == "gte":
        return left >= right
    if op == "lt":
        return left < right
    return left <= right


def _series_as_bool(series: pd.Series) -> pd.Series:
    """Truthy flags for workflows; 'false' / '0' stay False (unlike Series.astype(bool))."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def resolve_column_value(
    form_data: dict,
    *,
    df: pd.DataFrame,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Resolve the left-hand value from a table column aggregate.

    Returns (value, source_info), e.g.:
      {"value_source": "column", "column": "revenue", "aggregate": "sum"}
    """
    column = _pick(form_data, "column", "filter_column", "filterColumn")
    if not column or not str(column).strip():
        raise ValueError("Pick a table column to evaluate the condition.")

    column = str(column).strip()
    if column not in df.columns:
        raise ValueError(f'Column not found in data: "{column}"')

    aggregate = str(
        _pick(form_data, "aggregate", "agg", default="first") or "first"
    ).strip().lower()
    if aggregate not in _AGGREGATES:
        raise ValueError(
            f'Unsupported aggregate "{aggregate}". '
            f'Use one of: {", ".join(sorted(_AGGREGATES))}.'
        )

    source = {"value_source": "column", "column": column, "aggregate": aggregate}
    series = df[column]
    if aggregate == "first":
        if series.empty:
            raise ValueError(f'Column "{column}" has no rows to evaluate.')
        return series.iloc[0], source
    if aggregate == "any":
        return bool(_series_as_bool(series).any()), source
    if aggregate == "all":
        return bool(_series_as_bool(series).all()), source
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == 0:
        raise ValueError(f'Column "{column}" has no numeric values for {aggregate}.')
    agg_fn = {"mean": numeric.mean, "min": numeric.min, "max": numeric.max, "sum": numeric.sum}
    return float(agg_fn[aggregate]()), source


def evaluate_condition(left: Any, operator: str, right: Any) -> bool:
    op = normalize_router_operator(operator)
    if op not in _SUPPORTED_OPS:
        raise ValueError(f'Unsupported operator: "{operator}"')

    if op == "contains":
        if left is None or right is None:
            return False
        return str(right).lower() in str(left).lower()

    if _is_bool(left) or _is_bool(right):
        return _compare_booleans(left, right, op)

    left_num = _try_parse_number(left)
    right_num = _try_parse_number(right)
    if left_num is not None and right_num is not None:
        if op == "eq":
            return bool(np.isclose(left_num, right_num, equal_nan=False))
        if op == "ne":
            return not bool(np.isclose(left_num, right_num, equal_nan=False))
        return _apply_ordered_op(left_num, right_num, op)

    left_s = "" if left is None else str(left).strip()
    right_s = "" if right is None else str(right).strip()
    return _apply_ordered_op(left_s, right_s, op)


def parse_router_config(form_data: dict) -> Dict[str, Any]:
    operator = normalize_router_operator(
        _pick(form_data, "operator", "filter_operator", "filterOperator", default=">=")
    ) or "gte"
    threshold = _pick(form_data, *_THRESHOLD_KEYS)
    if threshold is None or (isinstance(threshold, str) and threshold.strip() == ""):
        raise ValueError("threshold / value is required for the condition.")

    column = _pick(form_data, "column", "filter_column", "filterColumn")
    if not column or not str(column).strip():
        raise ValueError("column is required for the condition.")

    return {
        "operator": operator,
        "threshold": threshold,
        "true_branch": _as_html_id_list(
            _pick(form_data, "true_branch", "trueBranch", "true_branches", "trueBranches")
        ),
        "false_branch": _as_html_id_list(
            _pick(form_data, "false_branch", "falseBranch", "false_branches", "falseBranches")
        ),
        "column": str(column).strip(),
        "aggregate": _pick(form_data, "aggregate", "agg", default="first"),
    }


def downstream_connection_html_ids(node_item: NodeItem) -> set:
    """html_ids of nodes with a direct Connection from this router in the same workflow."""
    # Local import avoids circular import if models loads this module during init.
    from node_editor.models import Connection

    if node_item.workflow_id is None:
        return set()
    return set(
        Connection.objects.filter(
            workflow_id=node_item.workflow_id,
            sourceId=node_item.html_id,
        ).values_list("targetId", flat=True)
    )


def validate_branch_html_ids(
    claimed: Sequence[str],
    *,
    allowed: set,
    label: str,
) -> List[str]:
    """
    Ensure every claimed branch html_id is a direct downstream connection target.
    Empty lists are allowed; unknown ids raise ValueError.
    """
    if not claimed:
        return []

    invalid = [hid for hid in claimed if hid not in allowed]
    if invalid:
        raise ValueError(
            f"{label} includes node(s) that are not direct downstream connections "
            f"of this router: {', '.join(invalid)}"
        )
    seen = set()
    out: List[str] = []
    for hid in claimed:
        if hid in seen:
            continue
        seen.add(hid)
        out.append(hid)
    return out


def resolve_validated_branches(
    node_item: NodeItem,
    true_branch: Sequence[str],
    false_branch: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Validate true/false branch ids against this router's outgoing Connections."""
    allowed = downstream_connection_html_ids(node_item)
    true_ids = validate_branch_html_ids(
        true_branch, allowed=allowed, label="true_branch"
    )
    false_ids = validate_branch_html_ids(
        false_branch, allowed=allowed, label="false_branch"
    )
    if not true_ids and not false_ids:
        raise ValueError("At least one branch must contain nodes.")
    overlap = set(true_ids) & set(false_ids)
    if overlap:
        raise ValueError(
            f"Nodes cannot exist in both branches: {', '.join(sorted(overlap))}"
        )
    return true_ids, false_ids


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return None if np.isnan(f) else f
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


def _empty_init_response(message: str) -> dict:
    return {
        "stats": dict(_EMPTY_STATS),
        "message": message,
        "route": None,
        "condition_met": None,
    }


def _resolve_parquet_file_id(node_item: NodeItem, form_data: dict) -> Optional[int]:
    if node_item.parent:
        parquet_file_id = (node_item.parent.response_data or {}).get("parquet_file_id")
        if parquet_file_id is not None:
            return int(parquet_file_id)
    input_data = form_data.get("input_data") or {}
    parquet_file_id = input_data.get("parquet_file_id")
    return int(parquet_file_id) if parquet_file_id is not None else None


def _parent_parquet_ref(node_item: NodeItem, form_data: dict) -> Optional[dict]:
    """Parent/input parquet metadata + preview fields without reading the file."""
    parent_response = (node_item.parent.response_data or {}) if node_item.parent else {}
    parquet_file_id = _resolve_parquet_file_id(node_item, form_data)
    if parquet_file_id is None:
        return None

    ref = {
        "parquet_file_id": parquet_file_id,
        "parquet_file_url": parent_response.get("parquet_file_url"),
        "parquet_file_title": parent_response.get("parquet_file_title"),
        "stats": parent_response.get("stats") or dict(_EMPTY_STATS),
        # Router does not own/copy the file — downstream reuses the parent parquet.
        "inherits_parent_data": True,
    }
    for key in (
        "plotly_figure",
        "figure",
        "preview_max_rows",
        "max_rows",
        "html_table",
        "table",
        "columns",
        "column_names",
    ):
        if key in parent_response:
            ref[key] = parent_response[key]
    return ref


def _load_parent_dataframe(node_item: NodeItem, form_data: dict) -> Optional[pd.DataFrame]:
    parquet_file_id = _resolve_parquet_file_id(node_item, form_data)
    if parquet_file_id is None:
        return None
    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def init_condition_router_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy parent's parquet refs; condition is not evaluated yet."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    parquet_ref = _parent_parquet_ref(node_item, node_item.formData or {})
    if parquet_ref is None:
        return _empty_init_response("Run the parent node first.")

    return {
        **parquet_ref,
        "message": "Condition not evaluated yet. Run the node to choose a branch.",
        "route": None,
        "condition_met": None,
    }


def condition_router(form_data: dict) -> dict:
    """
    Dispatcher entry (original_id: condition_router).

    Routes IF/ELSE without copying parquet. Reads the parent file into memory
    for column evaluation, but response always reuses parent parquet_file_id
    (inherits_parent_data=True).
    """
    try:
        node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")
        node_item = NodeItem.objects.get(id=node_item_id)

        if not node_item.parent:
            raise ValueError(
                "No input data. Connect this node to a data source first."
            )

        config = parse_router_config(form_data)
        true_ids, false_ids = resolve_validated_branches(
            node_item,
            config["true_branch"],
            config["false_branch"],
        )

        try:
            df = _load_parent_dataframe(node_item, form_data)
        except Document.DoesNotExist as e:
            raise ValueError("Parent parquet document not found.") from e
        if df is None:
            raise ValueError(
                "Column condition requires upstream parquet. Run the parent node first."
            )

        left_value, source_info = resolve_column_value(form_data, df=df)
        condition_met = evaluate_condition(
            left_value, config["operator"], config["threshold"]
        )
        route = "true" if condition_met else "false"
        active_ids = true_ids if condition_met else false_ids
        inactive_ids = false_ids if condition_met else true_ids

        result = _parent_parquet_ref(node_item, form_data) or {
            "stats": dict(_EMPTY_STATS),
            "message": "No parquet on parent.",
        }

        result.update({
            "route": route,
            "condition_met": condition_met,
            **source_info,
            "metric_value": _json_safe(left_value),
            "operator": config["operator"],
            "threshold": _json_safe(config["threshold"]),
            "active_ports": [route],
            "inactive_ports": ["false" if route == "true" else "true"],
            "true_branch": list(true_ids),
            "false_branch": list(false_ids),
            "active_branch_html_ids": list(active_ids),
            "inactive_branch_html_ids": list(inactive_ids),
            "status": "success",
        })
        return result

    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.") from None
    except ValueError:
        raise
    except Exception as e:
        logger.exception("Condition router failed")
        raise RuntimeError("Condition router execution failed") from e
