"""
Fuzzy Join node: approximate string matching between two upstream DataFrames
using RapidFuzz (contract version 1).
"""
from __future__ import annotations

import io
import re
import time
import unicodedata
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from django.core.files.base import ContentFile
from rapidfuzz import fuzz, process, utils
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import Connection, NodeItem
from node_editor.utils.data.merge import resolve_dataframe

_SCORER_MAP: Dict[str, Callable[..., float]] = {
    "ratio": fuzz.ratio,
    "partial_ratio": fuzz.partial_ratio,
    "token_sort_ratio": fuzz.token_sort_ratio,
    "token_set_ratio": fuzz.token_set_ratio,
    "WRatio": fuzz.WRatio,
    "QRatio": fuzz.QRatio,
}

_ALLOWED_SCORERS = frozenset(_SCORER_MAP.keys()) - {"QRatio"}
_PREPROCESSING_PROFILES = frozenset({"strict", "default", "aggressive", "custom"})
_OUTPUT_MODES = frozenset({"enriched", "join", "match_table"})
_UNMATCHED_HANDLING = frozenset({"keep", "drop", "separate_port"})
_CONFLICT_STRATEGIES = frozenset({"highest_score", "score_gap"})
_BLOCKING_STRATEGIES = frozenset({"first_letter", "length_bucket"})
_DEFAULT_STOPWORDS = frozenset({"fc", "united", "the", "club", "city"})
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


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


def _html_preview(df: Optional[pd.DataFrame]) -> str:
    if df is None or df.empty:
        return ""
    return df.head(20).to_html(index=False)


def build_key(row: pd.Series, columns: Sequence[str], separator: str = " ") -> str:
    parts: List[str] = []
    for col in columns:
        if col not in row.index:
            continue
        v = row[col]
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        s = str(v).strip()
        if s:
            parts.append(s)
    return separator.join(parts)


def _ascii_fold(text: str) -> str:
    try:
        from anyascii import anyascii

        return anyascii(text)
    except ImportError:
        return text.encode("ascii", "ignore").decode("ascii")


def _resolve_preprocessing_config(form_data: dict) -> dict:
    profile = str(
        _pick(
            form_data,
            "preprocessing_profile",
            default=_pick(
                form_data.get("preprocessing") or {},
                "preprocessing_profile",
                default="default",
            ),
        )
    ).lower()
    if profile not in _PREPROCESSING_PROFILES:
        profile = "default"

    custom = _pick(form_data, "custom") or {}
    if not isinstance(custom, dict):
        custom = {}
    prep_block = form_data.get("preprocessing") or {}
    if profile == "custom" and isinstance(prep_block.get("custom"), dict):
        custom = {**custom, **prep_block["custom"]}

    stopwords: List[str] = []
    if profile == "aggressive":
        stopwords = list(_DEFAULT_STOPWORDS)
    if profile == "custom" and custom.get("stopwords"):
        raw = custom["stopwords"]
        if isinstance(raw, list):
            stopwords = [str(w).strip().lower() for w in raw if str(w).strip()]

    if profile == "strict":
        return {
            "profile": profile,
            "lowercase": False,
            "trim": True,
            "remove_punctuation": False,
            "remove_stopwords": False,
            "unicode_normalize": False,
            "transliterate": False,
            "stopwords": stopwords,
        }
    if profile == "default":
        return {
            "profile": profile,
            "lowercase": True,
            "trim": True,
            "remove_punctuation": True,
            "remove_stopwords": False,
            "unicode_normalize": False,
            "transliterate": False,
            "stopwords": stopwords,
        }
    if profile == "aggressive":
        return {
            "profile": profile,
            "lowercase": True,
            "trim": True,
            "remove_punctuation": True,
            "remove_stopwords": True,
            "unicode_normalize": True,
            "transliterate": True,
            "stopwords": stopwords or list(_DEFAULT_STOPWORDS),
        }
    return {
        "profile": "custom",
        "lowercase": custom.get("lowercase", True) is not False,
        "trim": custom.get("trim", True) is not False,
        "remove_punctuation": custom.get("remove_punctuation", True) is not False,
        "remove_stopwords": bool(custom.get("remove_stopwords")),
        "unicode_normalize": bool(custom.get("unicode_normalize")),
        "transliterate": bool(custom.get("transliterate")),
        "stopwords": stopwords,
    }


def preprocess_string(
    text: str,
    config: dict,
    *,
    pre_cleaned: bool = False,
    cache: Optional[dict] = None,
) -> str:
    if text is None:
        return ""
    s = str(text)
    if pre_cleaned:
        return s.strip() if config.get("trim", True) else s

    if cache is not None and s in cache:
        return cache[s]

    if config.get("unicode_normalize"):
        s = unicodedata.normalize("NFKC", s)
    if config.get("transliterate"):
        s = _ascii_fold(s)
    if config.get("trim"):
        s = s.strip()
    if config.get("lowercase"):
        s = s.lower()
    if config.get("remove_punctuation"):
        s = _PUNCT_RE.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip()
    if config.get("remove_stopwords") and config.get("stopwords"):
        sw = {w.lower() for w in config["stopwords"]}
        s = " ".join(t for t in s.split() if t.lower() not in sw)

    if cache is not None:
        cache[s] = s
    return s


def _normalize_match_keys(form_data: dict) -> Tuple[List[str], List[str]]:
    mk = _pick(form_data, "match_keys", "matchKeys")
    if isinstance(mk, dict):
        left = mk.get("left") or mk.get("primary")
        right = mk.get("right") or mk.get("lookup")
        if left is not None and right is not None:
            left_cols = [str(c).strip() for c in (left if isinstance(left, list) else [left])]
            right_cols = [
                str(c).strip() for c in (right if isinstance(right, list) else [right])
            ]
            left_cols = [c for c in left_cols if c]
            right_cols = [c for c in right_cols if c]
            if left_cols and right_cols:
                return left_cols, right_cols

    legacy_left = _pick(form_data, "match_columns_left", "left_match_columns")
    legacy_right = _pick(form_data, "match_columns_right", "right_match_columns")
    if legacy_left and legacy_right:
        return (
            [str(c).strip() for c in legacy_left],
            [str(c).strip() for c in legacy_right],
        )

    raise ValueError(
        "match_keys.left and match_keys.right must each contain at least one column name."
    )


def _resolve_upstream_ids(form_data: dict, node: NodeItem) -> Tuple[int, int]:
    primary = _pick(form_data, "primary") or {}
    lookup = _pick(form_data, "lookup") or {}
    primary_id = _pick(primary, "node_item_id", "nodeItemId") or _pick(
        form_data, "left_node_item_id", "leftNodeItemId", "primary_node_item_id"
    )
    lookup_id = _pick(lookup, "node_item_id", "nodeItemId") or _pick(
        form_data, "right_node_item_id", "rightNodeItemId", "lookup_node_item_id"
    )
    if primary_id is not None and lookup_id is not None:
        return int(primary_id), int(lookup_id)

    conns = list(
        Connection.objects.filter(
            workflow=node.workflow,
            targetId=node.html_id,
        ).order_by("id")
    )
    if len(conns) < 2:
        raise ValueError(
            "Connect two upstream datasets and run them, "
            "or set primary.node_item_id and lookup.node_item_id."
        )

    def _node_id(html_id: str) -> Optional[int]:
        n = NodeItem.objects.filter(workflow=node.workflow, html_id=html_id).first()
        return n.id if n else None

    primary_html = _pick(primary, "source_html_id") or _pick(
        form_data, "primary_source_html_id", "left_source_html_id"
    )
    lookup_html = _pick(lookup, "source_html_id") or _pick(
        form_data, "lookup_source_html_id", "right_source_html_id"
    )
    if primary_html and lookup_html:
        pid, lid = _node_id(primary_html), _node_id(lookup_html)
        if pid and lid:
            return pid, lid

    first = _node_id(conns[0].sourceId)
    second = _node_id(conns[1].sourceId)
    if first is None or second is None:
        raise ValueError("Could not resolve upstream node items from connections.")
    return first, second


def _get_scorer(
    form_data: dict,
) -> Tuple[Callable[..., float], Optional[Callable[[str], str]], str]:
    scorer_raw = _pick(form_data, "scorer", "algorithm") or {}
    if isinstance(scorer_raw, str):
        method = scorer_raw
    else:
        method = _pick(scorer_raw, "method", default="token_set_ratio")

    method = str(method or "token_set_ratio")
    if method == "QRatio":
        method = "token_set_ratio"
    if method not in _ALLOWED_SCORERS:
        method = "token_set_ratio"

    fn = _SCORER_MAP[method]
    processor = utils.default_process if form_data.get("use_rapidfuzz_processor") else None
    return fn, processor, method


def _blocking_bucket_key(
    key: str,
    *,
    strategy: str,
    length_bucket_size: int,
    key_normalization: str,
) -> str:
    s = key or ""
    if key_normalization == "ascii":
        s = _ascii_fold(s).lower()
    else:
        s = s.lower()
    if strategy == "length_bucket":
        size = max(1, int(length_bucket_size or 3))
        return f"len:{len(s) // size}"
    if not s:
        return "_empty"
    return s[0]


def _build_blocking_index(
    normalized_keys: Sequence[str],
    *,
    strategy: str,
    length_bucket_size: int,
    key_normalization: str,
) -> Dict[str, List[int]]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for idx, key in enumerate(normalized_keys):
        bk = _blocking_bucket_key(
            key,
            strategy=strategy,
            length_bucket_size=length_bucket_size,
            key_normalization=key_normalization,
        )
        buckets[bk].append(idx)
    return buckets


def _apply_conflict_resolution(
    candidates: List[Tuple[int, float]],
    form_data: dict,
    lookup_weight: float,
) -> List[Tuple[int, float]]:
    if not candidates:
        return []

    cr = _pick(form_data, "conflict_resolution") or {}
    strategy = str(cr.get("strategy", "highest_score")).lower()
    max_n = max(1, int(_pick(form_data, "max_matches_per_row", default=1) or 1))

    scoring = _pick(form_data, "scoring_model") or {}
    tiebreak = bool(cr.get("use_dataset_weight_tiebreak")) or scoring.get(
        "tiebreak"
    ) == "dataset_weight"

    def sort_key(item: Tuple[int, float]) -> Tuple[float, float]:
        _idx, score = item
        weight = lookup_weight if tiebreak else 0.0
        return (-score, -weight)

    ordered = sorted(candidates, key=sort_key)

    if strategy == "score_gap":
        if len(ordered) < 2:
            return ordered[:max_n]
        winner_score = ordered[0][1]
        runner_score = ordered[1][1]
        gap = winner_score - runner_score
        gap_type = str(cr.get("score_gap_type", "absolute")).lower()
        min_gap = float(cr.get("min_score_gap", 5) or 0)
        if gap_type == "relative":
            ok = winner_score > 0 and (gap / winner_score * 100.0) >= min_gap
        else:
            ok = gap >= min_gap
        if not ok:
            return []
        return ordered[:max_n]

    if strategy not in _CONFLICT_STRATEGIES:
        pass
    return ordered[:max_n]


def _validate_columns(
    primary_df: pd.DataFrame,
    lookup_df: pd.DataFrame,
    left_cols: List[str],
    right_cols: List[str],
) -> None:
    missing_l = [c for c in left_cols if c not in primary_df.columns]
    missing_r = [c for c in right_cols if c not in lookup_df.columns]
    if missing_l:
        raise ValueError(f"Primary match column(s) not found: {', '.join(missing_l)}")
    if missing_r:
        raise ValueError(f"Lookup match column(s) not found: {', '.join(missing_r)}")


def _clamp_threshold(value: Any, default: float = 80.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(100.0, v))


def _dry_run_response(
    primary_df: pd.DataFrame,
    lookup_df: pd.DataFrame,
    form_data: dict,
    left_cols: List[str],
    right_cols: List[str],
    scorer_method: str,
) -> dict:
    blocking = _pick(form_data, "blocking") or {}
    lr, rr = len(primary_df), len(lookup_df)
    comparisons = lr * rr
    return {
        "dry_run": True,
        "primary_rows": lr,
        "lookup_rows": rr,
        "candidate_pairs": comparisons,
        "match_keys": {"left": left_cols, "right": right_cols},
        "scorer": scorer_method,
        "matching_threshold": _clamp_threshold(
            _pick(
                form_data,
                "matching_threshold",
                "similarity_threshold",
                "threshold",
                default=80,
            )
        ),
        "blocking_enabled": bool(blocking.get("enabled")),
        "message": "Dry-run summary only; run workflow to materialize fuzzy join.",
    }


def _row_without_internal(row: pd.Series) -> dict:
    return {
        k: v
        for k, v in row.to_dict().items()
        if not str(k).startswith("_")
    }


def _enrich_row(
    primary_row: pd.Series,
    lookup_row: Optional[pd.Series],
    *,
    prefix: str,
    include_score: bool,
    include_method: bool,
    include_source: bool,
    scorer_method: str,
    lookup_name: str,
    score: Optional[float],
) -> dict:
    out = _row_without_internal(primary_row)
    if lookup_row is not None:
        for col, val in lookup_row.items():
            if str(col).startswith("_"):
                continue
            out[f"{prefix}{col}"] = val
    if include_score:
        out["match_score"] = score
    if include_method:
        out["match_method"] = scorer_method if lookup_row is not None else None
    if include_source:
        out["matched_source_df"] = lookup_name if lookup_row is not None else None
    return out


def execute_fuzzy_join_dataframe(form_data: dict) -> dict:
    t0 = time.perf_counter()

    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    fuzzy_node = NodeItem.objects.get(id=node_item_id)

    primary_id, lookup_id = _resolve_upstream_ids(form_data, fuzzy_node)
    if primary_id == lookup_id:
        raise ValueError("Primary and lookup must be different upstream nodes.")

    workflow_id = fuzzy_node.workflow_id
    primary_df = resolve_dataframe(primary_id, workflow_id).copy()
    lookup_df = resolve_dataframe(lookup_id, workflow_id).copy()

    left_cols, right_cols = _normalize_match_keys(form_data)
    _validate_columns(primary_df, lookup_df, left_cols, right_cols)

    if _pick(form_data, "dry_run", "dryRun", default=False):
        _, _, method = _get_scorer(form_data)
        return _dry_run_response(
            primary_df, lookup_df, form_data, left_cols, right_cols, method
        )

    max_pairs = int(_pick(form_data, "max_candidate_pairs", default=1_000_000) or 1_000_000)
    if len(primary_df) * len(lookup_df) > max_pairs:
        raise ValueError(
            f"Too many candidate pairs ({len(primary_df) * len(lookup_df):,}); "
            "enable blocking or reduce dataset size."
        )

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

    primary_df["_match_str"] = primary_df.apply(
        lambda r: build_key(r, left_cols, separator), axis=1
    )
    lookup_df["_match_str"] = lookup_df.apply(
        lambda r: build_key(r, right_cols, separator), axis=1
    )

    primary_df["_match_str_norm"] = primary_df["_match_str"].map(
        lambda s: preprocess_string(
            s, prep_config, pre_cleaned=primary_pre_cleaned, cache=cache_norm
        )
    )
    lookup_df["_match_str_norm"] = lookup_df["_match_str"].map(
        lambda s: preprocess_string(
            s, prep_config, pre_cleaned=lookup_pre_cleaned, cache=cache_norm
        )
    )

    lookup_choices = lookup_df["_match_str_norm"].tolist()
    lookup_positions = list(range(len(lookup_df)))

    blocking_cfg = _pick(form_data, "blocking") or {}
    blocking_enabled = bool(blocking_cfg.get("enabled"))
    block_strategy = str(blocking_cfg.get("strategy", "first_letter"))
    if block_strategy not in _BLOCKING_STRATEGIES:
        block_strategy = "first_letter"
    block_key_norm = (
        "ascii" if blocking_cfg.get("key_normalization") == "ascii" else "lowercase"
    )
    length_bucket_size = int(blocking_cfg.get("length_bucket_size", 3) or 3)

    blocking_index: Optional[Dict[str, List[int]]] = None
    if blocking_enabled:
        blocking_index = _build_blocking_index(
            lookup_df["_match_str_norm"].tolist(),
            strategy=block_strategy,
            length_bucket_size=length_bucket_size,
            key_normalization=block_key_norm,
        )

    scorer_fn, processor, scorer_method = _get_scorer(form_data)
    threshold = _clamp_threshold(
        _pick(
            form_data,
            "matching_threshold",
            "similarity_threshold",
            "threshold",
            default=80,
        )
    )
    min_score = _clamp_threshold(_pick(form_data, "min_acceptable_score", "min_score", default=0))
    max_matches = max(1, int(_pick(form_data, "max_matches_per_row", default=1) or 1))

    output_cfg = _pick(form_data, "output") or {}
    output_mode = str(
        _pick(output_cfg, "mode", "output_mode", default="enriched")
    ).lower()
    if output_mode not in _OUTPUT_MODES:
        output_mode = "enriched"

    unmatched_handling = str(
        _pick(output_cfg, "unmatched_handling", "unmatched_handling", default="keep")
    ).lower()
    if unmatched_handling not in _UNMATCHED_HANDLING:
        unmatched_handling = "keep"

    col_cfg = output_cfg.get("columns") or _pick(form_data, "output_columns") or {}
    prefix = str(col_cfg.get("match_column_prefix", "matched_") or "matched_")
    include_score = col_cfg.get("include_match_score", True) is not False
    include_method = col_cfg.get("include_match_method", True) is not False
    include_source = (
        col_cfg.get("include_matched_source_df", col_cfg.get("include_matched_source"))
        is not False
    )

    output_ports = _pick(form_data, "output_ports") or {}
    want_unmatched_port = bool(output_ports.get("unmatched")) or (
        unmatched_handling == "separate_port"
    )
    want_debug = bool(output_ports.get("debug_matches")) or output_mode == "match_table"

    enriched_rows: List[dict] = []
    join_rows: List[dict] = []
    unmatched_rows: List[dict] = []
    debug_rows: List[dict] = []

    scores_for_avg: List[float] = []
    matched_primary_indices: set = set()

    extract_limit = max_matches
    if output_mode == "match_table" or want_debug:
        extract_limit = max(max_matches, len(lookup_choices))

    for p_idx, prow in primary_df.iterrows():
        pstr_norm = prow["_match_str_norm"]
        pstr_raw = prow["_match_str"]

        if blocking_enabled and blocking_index is not None:
            bucket = _blocking_bucket_key(
                pstr_norm,
                strategy=block_strategy,
                length_bucket_size=length_bucket_size,
                key_normalization=block_key_norm,
            )
            candidate_positions = blocking_index.get(bucket, [])
        else:
            candidate_positions = lookup_positions

        if not candidate_positions:
            candidates: List[Tuple[int, float]] = []
        else:
            sub_choices = [lookup_choices[i] for i in candidate_positions]
            extracted = process.extract(
                pstr_norm,
                sub_choices,
                scorer=scorer_fn,
                limit=extract_limit,
                processor=processor,
            )
            candidates = []
            for _choice, score, sub_idx in extracted:
                if score < threshold or score < min_score:
                    continue
                global_idx = candidate_positions[sub_idx]
                candidates.append((global_idx, float(score)))

        resolved = _apply_conflict_resolution(candidates, form_data, lookup_weight)

        accepted_indices = {gidx for gidx, _ in resolved}

        if want_debug or output_mode == "match_table":
            for gidx, score in candidates:
                lrow = lookup_df.iloc[gidx]
                debug_rows.append(
                    {
                        "primary_key": pstr_raw,
                        "lookup_key": lrow["_match_str"],
                        "score": score,
                        "primary_row_id": p_idx,
                        "lookup_row_id": lookup_df.index[gidx],
                        "accepted": gidx in accepted_indices,
                    }
                )

        if resolved:
            matched_primary_indices.add(p_idx)
            for gidx, score in resolved:
                scores_for_avg.append(score)
                lrow = lookup_df.iloc[gidx]
                if output_mode in ("enriched", "join"):
                    row = _enrich_row(
                        prow,
                        lrow,
                        prefix=prefix,
                        include_score=include_score,
                        include_method=include_method,
                        include_source=include_source,
                        scorer_method=scorer_method,
                        lookup_name=lookup_name,
                        score=score,
                    )
                    if output_mode == "enriched":
                        enriched_rows.append(row)
                    else:
                        join_rows.append(row)
        else:
            if unmatched_handling == "drop":
                continue
            if unmatched_handling == "separate_port":
                unmatched_rows.append(_row_without_internal(prow))
            elif output_mode in ("enriched", "join"):
                row = _enrich_row(
                    prow,
                    None,
                    prefix=prefix,
                    include_score=include_score,
                    include_method=include_method,
                    include_source=include_source,
                    scorer_method=scorer_method,
                    lookup_name=lookup_name,
                    score=None,
                )
                if output_mode == "enriched":
                    enriched_rows.append(row)
                else:
                    join_rows.append(row)

    if output_mode == "match_table":
        result_df = pd.DataFrame(debug_rows)
    elif output_mode == "join":
        result_df = pd.DataFrame(join_rows)
    else:
        result_df = pd.DataFrame(enriched_rows)

    drop_internal = [c for c in result_df.columns if str(c).startswith("_")]
    result_df = result_df.drop(columns=drop_internal, errors="ignore")

    unmatched_df = pd.DataFrame(unmatched_rows) if unmatched_rows else pd.DataFrame()
    if not unmatched_df.empty:
        unmatched_df = unmatched_df.drop(
            columns=[c for c in unmatched_df.columns if str(c).startswith("_")],
            errors="ignore",
        )

    debug_df = pd.DataFrame(debug_rows) if debug_rows else pd.DataFrame()

    total_primary = len(primary_df)
    matched_count = len(matched_primary_indices)
    unmatched_count = total_primary - matched_count
    avg_score = sum(scores_for_avg) / len(scores_for_avg) if scores_for_avg else 0.0

    match_stats = {
        "matched_rows": int(matched_count),
        "unmatched_rows": int(unmatched_count),
        "avg_score": round(avg_score, 2),
        "total_primary_rows": int(total_primary),
        "total_lookup_rows": int(len(lookup_df)),
    }

    out_doc = _persist_parquet(fuzzy_node, result_df)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    matched_html = _html_preview(result_df)
    response: Dict[str, Any] = {
        "html_table": matched_html,
        "matched_html_table": matched_html,
        "stats": {
            "rows": len(result_df),
            "columns": len(result_df.columns),
            "column_names": [str(c) for c in result_df.columns],
            "dtypes": _stats_dtypes(result_df) if not result_df.empty else {},
        },
        "match_stats": match_stats,
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
        "execution_time_ms": elapsed_ms,
    }

    if want_unmatched_port and (unmatched_df is not None or unmatched_handling == "separate_port"):
        response["unmatched_html_table"] = _html_preview(unmatched_df)

    if want_debug and not debug_df.empty:
        response["debug_matches_html_table"] = _html_preview(debug_df)

    return response


def fuzzy_join(form_data: dict) -> dict:
    """Dispatcher entry (original_id: fuzzy_join)."""
    try:
        return execute_fuzzy_join_dataframe(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e


def init_fuzzy_join_from_parent(node_item: NodeItem) -> dict:
    """On connection: placeholder until fuzzy join is applied."""
    incoming = Connection.objects.filter(
        workflow=node_item.workflow,
        targetId=node_item.html_id,
    ).count()
    if incoming == 0:
        msg = (
            "Connect two upstream tabular nodes to the left port "
            "(Read CSV/Excel/JSON, Filter, Merge, etc.)."
        )
    elif incoming == 1:
        msg = "Connect a second upstream dataset, then configure and apply fuzzy join."
    else:
        msg = "Configure match columns and apply fuzzy join to preview results."
    return {
        "html_table": "",
        "matched_html_table": "",
        "stats": {"rows": 0, "columns": 0, "column_names": [], "dtypes": {}},
        "match_stats": {
            "matched_rows": 0,
            "unmatched_rows": 0,
            "avg_score": 0,
        },
        "message": msg,
    }
