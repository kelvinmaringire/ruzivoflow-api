"""
Merge / Join node: combine upstream tabular datasets by join keys.

formData (MergeNodePanel):
  node_item_id, how / join_type, join_keys { left, right }, conflict_resolution,
  suffixes, keep_all_columns, output_columns, execution_mode, multi_input_mode,
  left_node_item_id, right_node_item_id, additional_node_item_ids, manual_renames.
"""
from __future__ import annotations

import io
import time
from functools import reduce
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import Connection, NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_JOIN_TYPES = frozenset({"inner", "left", "right", "outer"})
_CONFLICT_MODES = frozenset({"suffix", "drop_right", "drop_left", "manual"})
_EXECUTION_MODES = frozenset({"pandas", "sql", "hash", "streaming"})
_MULTI_INPUT_MODES = frozenset({"pairwise", "reduce"})


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _stats_dtypes(df: pd.DataFrame) -> Dict[str, str]:
    return {str(c): str(df[c].dtype) for c in df.columns}


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection, _ = Collection.objects.get_or_create(name="Parquet")
    parquet_filename = f"{node_item.html_id}.parquet"

    existing_doc = Document.objects.filter(
        title=node_item.html_id,
        collection=collection,
    ).first()

    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        return existing_doc

    return Document.objects.create(
        title=node_item.html_id,
        file=parquet_file,
        collection=collection,
    )


def _normalize_join_keys(form_data: dict) -> Tuple[List[str], List[str]]:
    jk = _pick(form_data, "join_keys", "joinKeys")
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

    key_mappings = _pick(form_data, "key_mappings", "keyMappings")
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

    left_on = _pick(form_data, "left_on", "leftOn")
    right_on = _pick(form_data, "right_on", "rightOn")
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


def _resolve_upstream_ids(form_data: dict, merge_node: NodeItem) -> Tuple[int, int]:
    left_id = _pick(form_data, "left_node_item_id", "leftNodeItemId")
    right_id = _pick(form_data, "right_node_item_id", "rightNodeItemId")
    if left_id is not None and right_id is not None:
        return int(left_id), int(right_id)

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

    left_html = _pick(form_data, "left_source_html_id", "leftSourceHtmlId")
    right_html = _pick(form_data, "right_source_html_id", "rightSourceHtmlId")
    if left_html and right_html:
        lid, rid = _node_id(left_html), _node_id(right_html)
        if lid and rid:
            return lid, rid

    first = _node_id(conns[0].sourceId)
    second = _node_id(conns[1].sourceId)
    if first is None or second is None:
        raise ValueError("Could not resolve upstream node items from connections.")
    return first, second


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


def _validate_sql_key_dtypes(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: List[str],
    right_on: List[str],
) -> None:
    for lo, ro in zip(left_on, right_on):
        ld, rd = left[lo].dtype, right[ro].dtype
        if ld != rd:
            raise ValueError(
                f"SQL mode: incompatible join key types for `{lo}` ({ld}) "
                f"vs `{ro}` ({rd}). Cast columns or use pandas execution mode."
            )


def merge_pair(
    left: pd.DataFrame,
    right: pd.DataFrame,
    form_data: dict,
    *,
    left_on: Optional[List[str]] = None,
    right_on: Optional[List[str]] = None,
) -> pd.DataFrame:
    if left_on is None or right_on is None:
        left_on, right_on = _normalize_join_keys(form_data)

    if len(left_on) != len(right_on) or not left_on:
        raise ValueError("join_keys.left and join_keys.right must be same non-zero length.")

    how = str(_pick(form_data, "how", "join_type", "joinType", default="inner")).lower()
    if how not in _JOIN_TYPES:
        raise ValueError(f'Unknown join type "{how}". Use inner, left, right, or outer.')

    resolution = str(
        _pick(form_data, "conflict_resolution", "conflictResolution", default="suffix")
    ).lower()
    if resolution not in _CONFLICT_MODES:
        raise ValueError(f'Unknown conflict_resolution "{resolution}".')

    suffixes_raw = _pick(form_data, "suffixes")
    if isinstance(suffixes_raw, (list, tuple)) and len(suffixes_raw) >= 2:
        suffixes = (str(suffixes_raw[0]), str(suffixes_raw[1]))
    else:
        left_suf = str(_pick(form_data, "left_suffix", "leftSuffix", default="_left"))
        right_suf = str(_pick(form_data, "right_suffix", "rightSuffix", default="_right"))
        suffixes = (left_suf, right_suf)

    execution_mode = str(
        _pick(form_data, "execution_mode", "executionMode", default="pandas")
    ).lower()
    if execution_mode not in _EXECUTION_MODES:
        raise ValueError(f'Unknown execution_mode "{execution_mode}".')

    left_work = left.copy()
    right_work = right.copy()
    _validate_keys_in_frames(left_work, right_work, left_on, right_on)

    if execution_mode == "sql":
        _validate_sql_key_dtypes(left_work, right_work, left_on, right_on)

    if resolution == "suffix":
        out = left_work.merge(
            right_work,
            how=how,
            left_on=left_on,
            right_on=right_on,
            suffixes=suffixes,
        )
    elif resolution == "drop_right":
        overlap = _non_key_overlap(left_work, right_work, left_on, right_on)
        right_work = right_work.drop(
            columns=[c for c in overlap if c in right_work.columns],
            errors="ignore",
        )
        out = left_work.merge(
            right_work, how=how, left_on=left_on, right_on=right_on
        )
    elif resolution == "drop_left":
        overlap = _non_key_overlap(left_work, right_work, left_on, right_on)
        left_work = left_work.drop(
            columns=[c for c in overlap if c in left_work.columns],
            errors="ignore",
        )
        out = left_work.merge(
            right_work, how=how, left_on=left_on, right_on=right_on
        )
    elif resolution == "manual":
        renames = _pick(form_data, "manual_renames", "manualRenames") or {}
        if isinstance(renames, dict) and renames:
            overlap = _non_key_overlap(left_work, right_work, left_on, right_on)
            rename_map = {
                col: str(new_name).strip()
                for col, new_name in renames.items()
                if col in overlap and str(new_name).strip()
            }
            right_work = right_work.rename(columns=rename_map)
        out = left_work.merge(
            right_work, how=how, left_on=left_on, right_on=right_on
        )
    else:
        raise ValueError(f"Unknown conflict_resolution: {resolution}")

    keep_all = _pick(form_data, "keep_all_columns", "keepAllColumns", default=True)
    if keep_all is False:
        output_columns = _pick(form_data, "output_columns", "outputColumns")
        if output_columns:
            cols = [c for c in output_columns if c in out.columns]
            if cols:
                out = out[cols]

    return out


def _dry_run_response(
    left: pd.DataFrame,
    right: pd.DataFrame,
    form_data: dict,
    left_on: List[str],
    right_on: List[str],
) -> dict:
    how = str(_pick(form_data, "how", "join_type", default="inner")).lower()
    lr, rr = len(left), len(right)
    est = lr + rr
    if how == "inner":
        est = min(lr, rr)
    elif how == "left":
        est = lr
    elif how == "right":
        est = rr
    overlap = _non_key_overlap(left, right, left_on, right_on)
    return {
        "dry_run": True,
        "estimated_rows_ceiling": est,
        "left_rows": lr,
        "right_rows": rr,
        "join_type": how,
        "join_keys": {"left": left_on, "right": right_on},
        "overlapping_non_key_columns": overlap,
        "message": "Dry-run estimate only; apply join to materialize result.",
    }


def merge_dataframe(form_data: dict) -> dict:
    """Load left/right (and optional extra) upstream parquet, join, persist result."""
    t0 = time.perf_counter()

    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    merge_node = NodeItem.objects.get(id=node_item_id)

    left_id, right_id = _resolve_upstream_ids(form_data, merge_node)
    workflow_id = merge_node.workflow_id

    left_df = resolve_dataframe(left_id, workflow_id)
    right_df = resolve_dataframe(right_id, workflow_id)

    left_on, right_on = _normalize_join_keys(form_data)

    if _pick(form_data, "dry_run", "dryRun", default=False):
        return _dry_run_response(left_df, right_df, form_data, left_on, right_on)

    extra_ids = _additional_upstream_ids(form_data)
    extra_dfs = (
        [resolve_dataframe(eid, workflow_id) for eid in extra_ids] if extra_ids else []
    )

    if extra_dfs:
        multi_mode = str(
            _pick(form_data, "multi_input_mode", "multiInputMode", default="pairwise")
        ).lower()
        if multi_mode not in _MULTI_INPUT_MODES:
            raise ValueError(f'Unknown multi_input_mode "{multi_mode}".')

        if multi_mode == "reduce":
            all_frames = [left_df, right_df] + extra_dfs
            result = reduce(
                lambda acc, nxt: merge_pair(
                    acc, nxt, form_data, left_on=left_on, right_on=right_on
                ),
                all_frames,
            )
        else:
            result = merge_pair(
                left_df, right_df, form_data, left_on=left_on, right_on=right_on
            )
            for extra_df in extra_dfs:
                result = merge_pair(
                    result,
                    extra_df,
                    form_data,
                    left_on=left_on,
                    right_on=right_on,
                )
    else:
        result = merge_pair(
            left_df, right_df, form_data, left_on=left_on, right_on=right_on
        )

    out_doc = _persist_parquet(merge_node, result)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(result, max_rows=preview_max_rows)

    return {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": {
            "rows": len(result),
            "columns": len(result.columns),
            "column_names": [str(c) for c in result.columns],
            "dtypes": _stats_dtypes(result),
        },
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
        "execution_time_ms": elapsed_ms,
    }


def merge(form_data: dict) -> dict:
    """Dispatcher entry (original_id: merge)."""
    try:
        return merge_dataframe(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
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
        msg = "Configure join keys and apply join to preview the merged result."
    return {
        "html_table": "",
        "stats": {"rows": 0, "columns": 0, "column_names": [], "dtypes": {}},
        "message": msg,
    }
