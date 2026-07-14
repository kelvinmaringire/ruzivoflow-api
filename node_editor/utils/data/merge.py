"""
Merge / Join node: combine upstream tabular datasets by join keys.

formData (MergeNodePanel):
  node_item_id, how / join_type, join_keys { left, right }, conflict_resolution,
  suffixes, keep_all_columns, output_columns, multi_input_mode,
  left_node_item_id, right_node_item_id, additional_node_item_ids, manual_renames
  (manualRenames: map overlapping non-key right column -> new unique name).

Multi-input (additional_node_item_ids): requires merge_steps / additionalJoinKeys —
one join-key mapping per merge after the first (left+right) pair. Each step uses
left keys on the accumulated result and right keys on the next input.

Optional formData (frontend):
  allow_many_to_many / allowManyToMany (bool, default true) — when false, block M:N joins.
  max_input_rows / maxInputRows — per-side input row cap (default: MERGE_MAX_INPUT_ROWS).
  max_result_rows / maxResultRows — output row cap (default: MERGE_MAX_RESULT_ROWS).
  max_memory_mb / maxMemoryMb — estimated peak memory cap (default: MERGE_MAX_MEMORY_MB).
  merge_timeout_seconds / mergeTimeoutSeconds — wall-clock limit (default: MERGE_TIMEOUT_SECONDS).
  max_estimated_output_rows / maxEstimatedOutputRows — alias for maxResultRows.

Response includes join_cardinality (per primary pair or steps[]) and warnings[].
See detect_join_cardinality() for the payload shape.
"""
from __future__ import annotations

import contextlib
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import pandas as pd
from django.conf import settings
from wagtail.documents.models import Document

from node_editor.models import Connection, NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

_JOIN_TYPES = frozenset({"inner", "left", "right", "outer"})
_CONFLICT_MODES = frozenset({"suffix", "drop_right", "drop_left", "manual"})
_MULTI_INPUT_MODES = frozenset({"pairwise", "reduce"})
_CARDINALITY_LABELS = {
    "one_to_one": "1:1",
    "one_to_many": "1:N",
    "many_to_one": "N:1",
    "many_to_many": "M:N",
}
_DEFAULT_MAX_INPUT_ROWS = 2_000_000
_DEFAULT_MAX_RESULT_ROWS = 5_000_000
_DEFAULT_MAX_MEMORY_MB = 1024
_DEFAULT_TIMEOUT_SECONDS = 300


class MergeTimeoutError(TimeoutError):
    """Raised when a merge exceeds the configured wall-clock limit."""


def _resolve_merge_limits(form_data: dict) -> dict:
    def _limit(*form_keys: str, setting_name: str, default: int) -> int:
        raw = _pick(form_data, *form_keys)
        if raw is not None:
            return max(1, int(raw))
        return int(getattr(settings, setting_name, default))

    max_result = _limit(
        "max_result_rows",
        "maxResultRows",
        "max_estimated_output_rows",
        "maxEstimatedOutputRows",
        setting_name="MERGE_MAX_RESULT_ROWS",
        default=_DEFAULT_MAX_RESULT_ROWS,
    )
    return {
        "max_input_rows": _limit(
            "max_input_rows",
            "maxInputRows",
            setting_name="MERGE_MAX_INPUT_ROWS",
            default=_DEFAULT_MAX_INPUT_ROWS,
        ),
        "max_result_rows": max_result,
        "max_memory_mb": _limit(
            "max_memory_mb",
            "maxMemoryMb",
            setting_name="MERGE_MAX_MEMORY_MB",
            default=_DEFAULT_MAX_MEMORY_MB,
        ),
        "timeout_seconds": _limit(
            "merge_timeout_seconds",
            "mergeTimeoutSeconds",
            setting_name="MERGE_TIMEOUT_SECONDS",
            default=_DEFAULT_TIMEOUT_SECONDS,
        ),
    }


def _dataframe_memory_mb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(deep=True).sum()) / (1024 * 1024)


def _estimate_result_memory_mb(
    left: pd.DataFrame,
    right: pd.DataFrame,
    estimated_rows: int,
) -> float:
    if estimated_rows <= 0:
        return 0.0
    left_bytes = int(left.memory_usage(deep=True).sum())
    right_bytes = int(right.memory_usage(deep=True).sum())
    left_bpr = left_bytes / max(len(left), 1)
    right_bpr = right_bytes / max(len(right), 1)
    return (estimated_rows * (left_bpr + right_bpr)) / (1024 * 1024)


def _estimate_peak_memory_mb(
    left: pd.DataFrame,
    right: pd.DataFrame,
    estimated_rows: int,
) -> float:
    """Conservative peak: inputs plus merge working copies and estimated result."""
    input_mb = _dataframe_memory_mb(left) + _dataframe_memory_mb(right)
    result_mb = _estimate_result_memory_mb(left, right, estimated_rows)
    return input_mb * 2 + result_mb


def _check_merge_timeout(deadline: Optional[float]) -> None:
    if deadline is not None and time.perf_counter() > deadline:
        raise MergeTimeoutError("Merge timed out before completing.")


@contextlib.contextmanager
def _merge_timeout(seconds: int) -> Iterator[Optional[float]]:
    """
    Enforce a wall-clock limit via deadline polling between merge steps.

    Safe in Django ASGI/WSGI worker threads (no SIGALRM).
    """
    if seconds <= 0:
        yield None
        return

    deadline = time.perf_counter() + seconds
    yield deadline
    _check_merge_timeout(deadline)


def _enforce_input_row_limits(
    df: pd.DataFrame,
    limits: dict,
    *,
    side: str,
) -> None:
    rows = len(df)
    cap = limits["max_input_rows"]
    if rows > cap:
        raise ValueError(
            f"{side.capitalize()} input has {rows:,} rows; limit is {cap:,} "
            f"(MERGE_MAX_INPUT_ROWS / maxInputRows)."
        )


def _enforce_pre_merge_limits(
    left: pd.DataFrame,
    right: pd.DataFrame,
    cardinality: dict,
    limits: dict,
) -> None:
    est_rows = cardinality["estimated_output_rows"]
    max_rows = limits["max_result_rows"]
    if est_rows > max_rows:
        raise ValueError(
            f"Estimated join output ({est_rows:,} rows) exceeds limit of "
            f"{max_rows:,} (MERGE_MAX_RESULT_ROWS / maxResultRows)."
        )

    peak_mb = _estimate_peak_memory_mb(left, right, est_rows)
    max_mb = limits["max_memory_mb"]
    if peak_mb > max_mb:
        raise ValueError(
            f"Estimated peak memory ({peak_mb:.1f} MB) exceeds limit of "
            f"{max_mb} MB (MERGE_MAX_MEMORY_MB / maxMemoryMb)."
        )


def _enforce_post_merge_limits(result: pd.DataFrame, limits: dict) -> None:
    rows = len(result)
    max_rows = limits["max_result_rows"]
    if rows > max_rows:
        raise ValueError(
            f"Join produced {rows:,} rows; limit is {max_rows:,} "
            f"(MERGE_MAX_RESULT_ROWS / maxResultRows)."
        )

    mem_mb = _dataframe_memory_mb(result)
    max_mb = limits["max_memory_mb"]
    if mem_mb > max_mb:
        raise ValueError(
            f"Join result uses {mem_mb:.1f} MB; limit is {max_mb} MB "
            f"(MERGE_MAX_MEMORY_MB / maxMemoryMb)."
        )


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _stats_dtypes(df: pd.DataFrame) -> Dict[str, str]:
    return {str(c): str(df[c].dtype) for c in df.columns}


def _parse_join_key_mapping(data: dict) -> Tuple[List[str], List[str]]:
    """Parse left/right join key lists from formData or a single merge step object."""
    jk = _pick(data, "join_keys", "joinKeys")
    if (
        isinstance(jk, dict)
        and isinstance(jk.get("left"), list)
        and isinstance(jk.get("right"), list)
        and len(jk["left"]) == len(jk["right"])
        and len(jk["left"]) > 0
    ):
        left_on = [str(c).strip() for c in jk["left"] if str(c).strip()]
        right_on = [str(c).strip() for c in jk["right"] if str(c).strip()]
        if len(left_on) == len(jk["left"]) and len(left_on) == len(right_on):
            return left_on, right_on

    key_mappings = _pick(data, "key_mappings", "keyMappings")
    if isinstance(key_mappings, list) and key_mappings:
        left_on, right_on = [], []
        for m in key_mappings:
            if not isinstance(m, dict):
                continue
            lo = _pick(m, "left", "left_on", "leftOn")
            ro = _pick(m, "right", "right_on", "rightOn")
            if lo is not None and ro is not None:
                left_on.append(str(lo).strip())
                right_on.append(str(ro).strip())
        if left_on and len(left_on) == len(right_on):
            return left_on, right_on

    left_on = _pick(data, "left_on", "leftOn", "left")
    right_on = _pick(data, "right_on", "rightOn", "right")
    if isinstance(left_on, list) and isinstance(right_on, list):
        n = min(len(left_on), len(right_on))
        if n > 0:
            return [str(left_on[i]).strip() for i in range(n)], [
                str(right_on[i]).strip() for i in range(n)
            ]

    raise ValueError(
        "join_keys.left and join_keys.right must be same non-zero length "
        "(aligned key pairs)."
    )


def _resolve_merge_step_keys(
    form_data: dict,
    extra_count: int,
) -> List[Tuple[List[str], List[str]]]:
    """
    Return join keys for each merge step: [left+right, then each additional input].

    Step 0 uses join_keys on left_df + right_df. Steps 1..N use merge_steps[i-1]
    to join the accumulated result (left keys) with extra_dfs[i] (right keys).
    """
    step_keys = [_parse_join_key_mapping(form_data)]
    if extra_count == 0:
        return step_keys

    raw_steps = _pick(
        form_data,
        "merge_steps",
        "mergeSteps",
        "additional_join_keys",
        "additionalJoinKeys",
    )
    if not raw_steps:
        raise ValueError(
            f"Multi-input merge with {extra_count} additional dataset(s) requires "
            "merge_steps / additionalJoinKeys with one join-key mapping per extra "
            "input. Each step.left keys match the accumulated result; step.right "
            "keys match that additional input."
        )
    if not isinstance(raw_steps, list):
        raise ValueError("merge_steps / additionalJoinKeys must be a list.")
    if len(raw_steps) != extra_count:
        raise ValueError(
            f"merge_steps must contain {extra_count} mapping(s) for additional "
            f"inputs; got {len(raw_steps)}."
        )

    for i, step in enumerate(raw_steps):
        if not isinstance(step, dict):
            raise ValueError(f"merge_steps[{i}] must be an object with join keys.")
        try:
            step_keys.append(_parse_join_key_mapping(step))
        except ValueError as exc:
            raise ValueError(f"merge_steps[{i}]: {exc}") from exc

    return step_keys


def _validate_distinct_upstream_pair(left_id: int, right_id: int) -> Tuple[int, int]:
    left_id, right_id = int(left_id), int(right_id)
    if left_id == right_id:
        raise ValueError("Left and right datasets must be different.")
    return left_id, right_id


def _resolve_upstream_ids(form_data: dict, merge_node: NodeItem) -> Tuple[int, int]:
    left_html = _pick(form_data, "left_source_html_id", "leftSourceHtmlId")
    right_html = _pick(form_data, "right_source_html_id", "rightSourceHtmlId")
    if left_html and right_html and str(left_html).strip() == str(right_html).strip():
        raise ValueError("Left and right datasets must be different.")

    left_id = _pick(form_data, "left_node_item_id", "leftNodeItemId")
    right_id = _pick(form_data, "right_node_item_id", "rightNodeItemId")
    if left_id is not None and right_id is not None:
        return _validate_distinct_upstream_pair(int(left_id), int(right_id))

    conns = list(
        Connection.objects.filter(
            workflow=merge_node.workflow,
            targetId=merge_node.html_id,
        ).order_by("id")
    )
    if len(conns) < 2:
        raise ValueError(
            "Connect at least two upstream datasets and run them, "
            "or set left_node_item_id and right_node_item_id."
        )

    def _node_id(html_id: str) -> Optional[int]:
        n = NodeItem.objects.filter(
            workflow=merge_node.workflow, html_id=html_id
        ).first()
        return n.id if n else None

    if left_html and right_html:
        lid, rid = _node_id(left_html), _node_id(right_html)
        if lid and rid:
            return _validate_distinct_upstream_pair(lid, rid)

    first = _node_id(conns[0].sourceId)
    second = _node_id(conns[1].sourceId)
    if first is None or second is None:
        raise ValueError("Could not resolve upstream node items from connections.")
    return _validate_distinct_upstream_pair(first, second)


def _additional_upstream_ids(form_data: dict) -> List[int]:
    raw = _pick(form_data, "additional_node_item_ids", "additionalNodeItemIds")
    if not raw:
        return []
    if not isinstance(raw, list):
        raise ValueError("additional_node_item_ids must be a list.")
    return [int(x) for x in raw]


def resolve_dataframe(node_item_id: int, workflow_id: int) -> pd.DataFrame:
    """Load tabular data from an upstream node's last execution (parquet)."""
    try:
        upstream = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist as e:
        raise ValueError(f"Upstream NodeItem {node_item_id} does not exist.") from e

    if upstream.workflow_id != workflow_id:
        raise ValueError(
            f"Upstream node {node_item_id} is not in the same workflow as the merge node."
        )

    response = upstream.response_data or {}
    parquet_file_id = response.get("parquet_file_id")
    if parquet_file_id is None:
        raise ValueError(
            f"No tabular data for upstream node «{upstream.name}». "
            "Run that node first."
        )

    try:
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist as e:
        raise ValueError(
            f"Parquet document {parquet_file_id} for upstream node not found."
        ) from e

    with parquet_doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _non_key_overlap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: Sequence[str],
    right_on: Sequence[str],
) -> List[str]:
    keys_l, keys_r = set(left_on), set(right_on)
    return [
        c
        for c in right.columns
        if c in left.columns and c not in keys_l and c not in keys_r
    ]


def _normalize_manual_renames(raw) -> Dict[str, str]:
    """Accept manualRenames as a dict or list of mapping objects from the frontend."""
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {
            str(k): str(v).strip()
            for k, v in raw.items()
            if v is not None and str(v).strip()
        }
    if isinstance(raw, list):
        out: Dict[str, str] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            src = _pick(
                item,
                "column",
                "from",
                "source",
                "right",
                "rightColumn",
                "oldName",
            )
            dst = _pick(item, "new_name", "newName", "to", "target", "name")
            if src is not None and dst is not None:
                target = str(dst).strip()
                if target:
                    out[str(src).strip()] = target
        return out
    raise ValueError(
        "manual_renames / manualRenames must be an object or array of column mappings."
    )


def _resolve_conflict_resolution(form_data: dict) -> Tuple[str, Dict[str, str]]:
    """Parse conflict_resolution string or nested { mode, renames } object."""
    raw = _pick(form_data, "conflict_resolution", "conflictResolution", default="suffix")
    nested_renames: Dict[str, str] = {}
    if isinstance(raw, dict):
        resolution = str(
            _pick(raw, "mode", "type", "resolution", default="manual")
        ).lower()
        nested_renames = _normalize_manual_renames(
            _pick(raw, "renames", "manual_renames", "manualRenames") or {}
        )
    else:
        resolution = str(raw).lower()

    top_level = _normalize_manual_renames(
        _pick(form_data, "manual_renames", "manualRenames") or {}
    )
    renames = {**nested_renames, **top_level}
    return resolution, renames


def _validate_manual_renames(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: List[str],
    right_on: List[str],
    rename_map: Dict[str, str],
) -> None:
    """Reject manual renames that would duplicate columns in the merge output."""
    if not rename_map:
        return

    overlap = set(_non_key_overlap(left, right, left_on, right_on))
    keys_l, keys_r = set(left_on), set(right_on)
    same_key_names = left_on == right_on

    unknown = sorted(c for c in rename_map if c not in overlap)
    if unknown:
        raise ValueError(
            "manual_renames only applies to overlapping non-key columns; "
            f"unknown: {', '.join(unknown)}."
        )

    targets: List[str] = []
    for old_name, new_name in rename_map.items():
        target = str(new_name).strip()
        if not target:
            raise ValueError(
                f'manual_renames "{old_name}" must map to a non-empty column name.'
            )
        if target == old_name:
            raise ValueError(
                f'manual_renames "{old_name}" must map to a different column name.'
            )
        if target in keys_l or target in keys_r:
            raise ValueError(
                f'manual_renames cannot rename "{old_name}" to "{target}" '
                f"because it is a join key."
            )
        targets.append(target)

    dup_targets = sorted({t for t in targets if targets.count(t) > 1})
    if dup_targets:
        raise ValueError(
            "manual_renames has duplicate target names: "
            + ", ".join(dup_targets)
        )

    final_columns = list(left.columns)
    for col in right.columns:
        if col in keys_r and same_key_names:
            continue
        name = rename_map.get(col, col)
        if name in final_columns:
            raise ValueError(
                f'manual_renames would duplicate output column "{name}".'
            )
        final_columns.append(name)


def _validate_keys_in_frames(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: List[str],
    right_on: List[str],
) -> None:
    missing_l = [c for c in left_on if c not in left.columns]
    missing_r = [c for c in right_on if c not in right.columns]
    if missing_l:
        raise ValueError(f"Left join key column(s) not found: {', '.join(missing_l)}")
    if missing_r:
        raise ValueError(f"Right join key column(s) not found: {', '.join(missing_r)}")


def _side_key_stats(df: pd.DataFrame, key_cols: List[str]) -> dict:
    """Duplicate detection on composite join keys via pandas duplicated()."""
    row_count = len(df)
    if row_count == 0 or not key_cols:
        return {
            "row_count": row_count,
            "unique_keys": 0,
            "duplicate_key_rows": 0,
            "extra_rows_from_duplicates": 0,
            "has_duplicate_keys": False,
            "max_key_frequency": 0,
            "join_keys": list(key_cols),
        }

    keys = df[key_cols]
    unique_keys = int(keys.drop_duplicates().shape[0])
    duplicate_key_rows = int(keys.duplicated(keep=False).sum())
    extra_rows = row_count - unique_keys
    freq = keys.groupby(key_cols, dropna=False, observed=False).size()
    return {
        "row_count": row_count,
        "unique_keys": unique_keys,
        "duplicate_key_rows": duplicate_key_rows,
        "extra_rows_from_duplicates": extra_rows,
        "has_duplicate_keys": extra_rows > 0,
        "max_key_frequency": int(freq.max()),
        "join_keys": list(key_cols),
    }


def _join_relationship(left_has_dup: bool, right_has_dup: bool) -> str:
    if not left_has_dup and not right_has_dup:
        return "one_to_one"
    if not left_has_dup and right_has_dup:
        return "one_to_many"
    if left_has_dup and not right_has_dup:
        return "many_to_one"
    return "many_to_many"


def _align_key_counts(
    df: pd.DataFrame,
    key_cols: List[str],
    *,
    count_name: str,
) -> pd.DataFrame:
    return (
        df.groupby(key_cols, dropna=False, observed=False)
        .size()
        .reset_index(name=count_name)
    )


def _estimate_join_rows(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: List[str],
    right_on: List[str],
    how: str,
) -> int:
    """Estimate output row count from per-key frequencies (matches pandas merge semantics)."""
    lr, rr = len(left), len(right)
    if how == "right":
        return _estimate_join_rows(right, left, right_on, left_on, "left")
    if how == "inner" and (lr == 0 or rr == 0):
        return 0
    if how == "left" and lr == 0:
        return 0
    if how == "outer" and lr == 0 and rr == 0:
        return 0
    if how == "outer" and lr == 0:
        return rr
    if how == "outer" and rr == 0:
        return lr

    l_counts = _align_key_counts(left, left_on, count_name="l")
    r_counts = _align_key_counts(right, right_on, count_name="r")
    if left_on != right_on:
        r_counts = r_counts.rename(columns=dict(zip(right_on, left_on)))

    if how == "inner":
        merged = l_counts.merge(r_counts, on=left_on, how="inner")
        if merged.empty:
            return 0
        return int((merged["l"] * merged["r"]).sum())

    if how == "left":
        merged = l_counts.merge(r_counts, on=left_on, how="left")
        merged["r"] = merged["r"].fillna(1)
        return int((merged["l"] * merged["r"]).sum())

    if how == "outer":
        inner = _estimate_join_rows(left, right, left_on, right_on, "inner")
        left_only = l_counts.merge(r_counts, on=left_on, how="left", indicator=True)
        left_unmatched = int(
            left_only.loc[left_only["_merge"] == "left_only", "l"].sum()
        )
        right_only = r_counts.merge(l_counts, on=left_on, how="left", indicator=True)
        right_unmatched = int(
            right_only.loc[right_only["_merge"] == "left_only", "r"].sum()
        )
        return inner + left_unmatched + right_unmatched

    raise ValueError(f'Unknown join type "{how}".')


def detect_join_cardinality(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: List[str],
    right_on: List[str],
    how: str,
) -> dict:
    """
    Detect join cardinality from duplicate join keys and estimate output size.

    Returned dict is suitable for response_data.join_cardinality on the frontend.
    """
    left_stats = _side_key_stats(left, left_on)
    right_stats = _side_key_stats(right, right_on)
    relationship = _join_relationship(
        left_stats["has_duplicate_keys"],
        right_stats["has_duplicate_keys"],
    )
    estimated = _estimate_join_rows(left, right, left_on, right_on, how)
    lr, rr = left_stats["row_count"], right_stats["row_count"]
    baseline = max(lr, rr, 1)
    explosion_factor = round(estimated / baseline, 2) if estimated > baseline else 1.0
    naive_ceiling = lr * rr

    return {
        "relationship": relationship,
        "label": _CARDINALITY_LABELS[relationship],
        "join_type": how,
        "left": left_stats,
        "right": right_stats,
        "estimated_output_rows": estimated,
        "naive_cartesian_ceiling": naive_ceiling,
        "explosion_factor": explosion_factor,
    }


def _join_cardinality_warnings(cardinality: dict) -> List[dict]:
    warnings: List[dict] = []
    rel = cardinality["relationship"]
    est = cardinality["estimated_output_rows"]
    lr = cardinality["left"]["row_count"]
    rr = cardinality["right"]["row_count"]
    keys = list(
        dict.fromkeys(
            cardinality["left"]["join_keys"] + cardinality["right"]["join_keys"]
        )
    )

    if rel == "many_to_many":
        warnings.append(
            {
                "severity": "high",
                "message": "Many-to-many join detected",
                "explanation": (
                    f"Duplicate join keys on both sides. Estimated output: {est:,} rows "
                    f"(from {lr:,} left + {rr:,} right). "
                    "Deduplicate keys or aggregate before joining."
                ),
                "columns": keys,
            }
        )
    elif rel == "one_to_many":
        warnings.append(
            {
                "severity": "medium",
                "message": "One-to-many join detected",
                "explanation": (
                    f"Right-side join keys are duplicated ({est:,} estimated output rows "
                    f"from {lr:,} left + {rr:,} right)."
                ),
                "columns": keys,
            }
        )
    elif rel == "many_to_one":
        warnings.append(
            {
                "severity": "medium",
                "message": "Many-to-one join detected",
                "explanation": (
                    f"Left-side join keys are duplicated ({est:,} estimated output rows "
                    f"from {lr:,} left + {rr:,} right)."
                ),
                "columns": keys,
            }
        )

    if cardinality["explosion_factor"] >= 10 and rel != "one_to_one":
        warnings.append(
            {
                "severity": "high",
                "message": "Join may explode row count",
                "explanation": (
                    f"Estimated {est:,} output rows is "
                    f"{cardinality['explosion_factor']}× the larger input "
                    f"(cartesian ceiling {cardinality['naive_cartesian_ceiling']:,})."
                ),
                "columns": keys,
            }
        )

    return warnings


def _enforce_cardinality_policy(form_data: dict, cardinality: dict) -> None:
    allow_m2m = _pick(form_data, "allow_many_to_many", "allowManyToMany", default=True)
    if not allow_m2m and cardinality["relationship"] == "many_to_many":
        est = cardinality["estimated_output_rows"]
        raise ValueError(
            "Many-to-many join blocked: duplicate join keys on both sides "
            f"(estimated {est:,} output rows). Deduplicate keys or set "
            "allowManyToMany to true."
        )


def _apply_output_column_selection(
    df: pd.DataFrame,
    output_columns: Sequence[str],
) -> pd.DataFrame:
    if not output_columns:
        return df
    missing = [str(c) for c in output_columns if str(c) not in df.columns]
    if missing:
        if len(missing) == 1:
            raise ValueError(f"Output column {missing[0]} does not exist.")
        raise ValueError(
            "Output columns do not exist: " + ", ".join(missing) + "."
        )
    return df[[str(c) for c in output_columns]]


def merge_pair(
    left: pd.DataFrame,
    right: pd.DataFrame,
    form_data: dict,
    *,
    left_on: Optional[List[str]] = None,
    right_on: Optional[List[str]] = None,
) -> pd.DataFrame:
    if left_on is None or right_on is None:
        left_on, right_on = _parse_join_key_mapping(form_data)

    if len(left_on) != len(right_on) or not left_on:
        raise ValueError("join_keys.left and join_keys.right must be same non-zero length.")

    how = str(_pick(form_data, "how", "join_type", "joinType", default="inner")).lower()
    if how not in _JOIN_TYPES:
        raise ValueError(f'Unknown join type "{how}". Use inner, left, right, or outer.')

    resolution, manual_renames_map = _resolve_conflict_resolution(form_data)
    if resolution not in _CONFLICT_MODES:
        raise ValueError(f'Unknown conflict_resolution "{resolution}".')

    suffixes_raw = _pick(form_data, "suffixes")
    if isinstance(suffixes_raw, (list, tuple)) and len(suffixes_raw) >= 2:
        suffixes = (str(suffixes_raw[0]), str(suffixes_raw[1]))
    else:
        left_suf = str(_pick(form_data, "left_suffix", "leftSuffix", default="_left"))
        right_suf = str(_pick(form_data, "right_suffix", "rightSuffix", default="_right"))
        suffixes = (left_suf, right_suf)

    if resolution == "suffix" and suffixes[0] == suffixes[1]:
        raise ValueError(
            "Left and right suffixes must be different; identical suffixes "
            "produce duplicate column names."
        )

    left_work = left.copy()
    right_work = right.copy()
    _validate_keys_in_frames(left_work, right_work, left_on, right_on)

    if resolution == "suffix":
        out = left_work.merge(
            right_work,
            how=how,
            left_on=left_on,
            right_on=right_on,
            suffixes=suffixes,
        )
    else:
        overlap = _non_key_overlap(left_work, right_work, left_on, right_on)
        if resolution == "drop_right":
            right_work = right_work.drop(columns=overlap, errors="ignore")
            out = left_work.merge(
                right_work, how=how, left_on=left_on, right_on=right_on
            )
        elif resolution == "drop_left":
            left_work = left_work.drop(columns=overlap, errors="ignore")
            out = left_work.merge(
                right_work, how=how, left_on=left_on, right_on=right_on
            )
        elif resolution == "manual":
            if overlap:
                missing = sorted(c for c in overlap if c not in manual_renames_map)
                if missing:
                    raise ValueError(
                        "conflict_resolution is manual; manual_renames must map every "
                        "overlapping non-key column. Missing: "
                        + ", ".join(missing)
                    )
                rename_map = {col: manual_renames_map[col] for col in overlap}
                _validate_manual_renames(
                    left_work, right_work, left_on, right_on, rename_map
                )
                right_work = right_work.rename(columns=rename_map)
            out = left_work.merge(
                right_work, how=how, left_on=left_on, right_on=right_on
            )
        else:
            raise ValueError(f'Unknown conflict_resolution "{resolution}".')

    keep_all = _pick(form_data, "keep_all_columns", "keepAllColumns", default=True)
    if keep_all is False:
        output_columns = _pick(form_data, "output_columns", "outputColumns")
        if output_columns:
            out = _apply_output_column_selection(out, output_columns)

    return out


def merge_dataframe(form_data: dict) -> dict:
    """Load left/right (and optional extra) upstream parquet, join, persist result."""
    t0 = time.perf_counter()
    limits = _resolve_merge_limits(form_data)

    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    merge_node = NodeItem.objects.get(id=node_item_id)

    left_id, right_id = _resolve_upstream_ids(form_data, merge_node)
    workflow_id = merge_node.workflow_id

    with _merge_timeout(limits["timeout_seconds"]) as deadline:
        left_df = resolve_dataframe(left_id, workflow_id)
        right_df = resolve_dataframe(right_id, workflow_id)
        _enforce_input_row_limits(left_df, limits, side="left")
        _enforce_input_row_limits(right_df, limits, side="right")

        extra_ids = _additional_upstream_ids(form_data)
        extra_dfs = (
            [resolve_dataframe(eid, workflow_id) for eid in extra_ids]
            if extra_ids
            else []
        )
        for i, extra_df in enumerate(extra_dfs):
            _enforce_input_row_limits(extra_df, limits, side=f"extra input {i + 1}")

        step_keys = _resolve_merge_step_keys(form_data, len(extra_dfs))
        how = str(
            _pick(form_data, "how", "join_type", "joinType", default="inner")
        ).lower()
        if how not in _JOIN_TYPES:
            raise ValueError(f'Unknown join type "{how}". Use inner, left, right, or outer.')

        cardinality_steps: List[dict] = []
        warnings: List[dict] = []

        def _merge_step(
            left: pd.DataFrame,
            right: pd.DataFrame,
            pair: List[str],
            *,
            key_index: int,
        ) -> pd.DataFrame:
            left_on, right_on = step_keys[key_index]
            _check_merge_timeout(deadline)
            card = detect_join_cardinality(left, right, left_on, right_on, how)
            _enforce_pre_merge_limits(left, right, card, limits)
            _enforce_cardinality_policy(form_data, card)
            cardinality_steps.append({"pair": pair, **card})
            warnings.extend(_join_cardinality_warnings(card))
            out = merge_pair(
                left, right, form_data, left_on=left_on, right_on=right_on
            )
            _enforce_post_merge_limits(out, limits)
            return out

        if extra_dfs:
            multi_mode = str(
                _pick(form_data, "multi_input_mode", "multiInputMode", default="pairwise")
            ).lower()
            if multi_mode not in _MULTI_INPUT_MODES:
                raise ValueError(f'Unknown multi_input_mode "{multi_mode}".')

            if multi_mode == "reduce":
                all_frames = [left_df, right_df] + extra_dfs
                result = all_frames[0]
                for i, nxt in enumerate(all_frames[1:], start=1):
                    left_label = "left" if i == 1 else f"merged_{i - 1}"
                    right_label = "right" if i == 1 else f"input_{i}"
                    result = _merge_step(
                        result, nxt, [left_label, right_label], key_index=i - 1
                    )
            else:
                result = _merge_step(
                    left_df, right_df, ["left", "right"], key_index=0
                )
                for i, extra_df in enumerate(extra_dfs, start=1):
                    result = _merge_step(
                        result,
                        extra_df,
                        [f"merged_{i}", f"extra_{i}"],
                        key_index=i,
                    )
        else:
            result = _merge_step(left_df, right_df, ["left", "right"], key_index=0)

    join_cardinality: dict
    if len(cardinality_steps) == 1:
        step = cardinality_steps[0]
        join_cardinality = {k: v for k, v in step.items() if k != "pair"}
    else:
        join_cardinality = {
            "steps": cardinality_steps,
            "relationship": cardinality_steps[-1]["relationship"],
            "label": cardinality_steps[-1]["label"],
            "estimated_output_rows": cardinality_steps[-1]["estimated_output_rows"],
        }

    out_doc = persist_node_parquet(merge_node, result)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return {
        **table_preview_payload(result, form_data),
        "stats": {
            "rows": len(result),
            "columns": len(result.columns),
            "column_names": [str(c) for c in result.columns],
            "dtypes": _stats_dtypes(result),
        },
        "join_cardinality": join_cardinality,
        "resource_limits": {
            **limits,
            "result_memory_mb": round(_dataframe_memory_mb(result), 2),
        },
        "warnings": warnings,
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
        "execution_time_ms": elapsed_ms,
    }


def merge(form_data: dict) -> dict:
    """Dispatcher entry (original_id: merge)."""
    try:
        return merge_dataframe(form_data)
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.") from None
    except (ValueError, MergeTimeoutError):
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e


def init_merge_from_parent(node_item: NodeItem) -> dict:
    """On connection: placeholder until join is applied (multi-input node)."""
    incoming = Connection.objects.filter(
        workflow=node_item.workflow,
        targetId=node_item.html_id,
    ).count()
    if incoming == 0:
        msg = "Connect two or more upstream datasets to the left port."
    elif incoming == 1:
        msg = "Connect a second upstream dataset, then configure and apply join."
    else:
        msg = (
            "Configure join keys for each input pair and apply join. "
            "Multi-input merges need merge_steps / additionalJoinKeys per extra dataset."
        )
    return {
        "html_table": "",
        "stats": {"rows": 0, "columns": 0, "column_names": [], "dtypes": {}},
        "message": msg,
    }
