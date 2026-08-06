"""
Safe DataFrame -> parquet conversion for node artifacts.

Every read/transform node persists its output as parquet, and pyarrow is much
stricter about types than pandas is: an ``object`` column has to hold one kind
of value for the whole column or conversion fails outright. Real-world source
data breaks that rule constantly (suppressed markers mixed into a numeric
column, JSON blobs from an API, chunk-by-chunk dtype inference in read_csv), so
columns are normalized here before the write instead of letting pyarrow raise
from deep inside each node.
"""
from __future__ import annotations

import io
import json

import pandas as pd


def _is_null(value):
    """None/NaN check that tolerates list and dict cells (``pd.isna`` returns an array)."""
    if value is None:
        return True
    if isinstance(value, (list, dict, tuple, set)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _value_kind(value):
    """Coarse type bucket used to decide whether a column is mixed.

    int and float share the "number" bucket on purpose - pyarrow unifies those
    to double on its own, so a column of ints and floats needs no rewriting.
    """
    if isinstance(value, (list, dict, tuple, set)):
        return "json"
    if isinstance(value, str):
        return "str"
    if isinstance(value, bytes):
        return "bytes"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "other"


def _to_json_text(value):
    if _is_null(value):
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def mixed_type_columns(df):
    """Object columns whose non-null values are not all the same kind."""
    mixed = []
    for col in df.columns:
        if df[col].dtype != object:
            continue
        kinds = {_value_kind(v) for v in df[col] if not _is_null(v)}
        if "json" in kinds or len(kinds) > 1:
            mixed.append(col)
    return mixed


def sanitize_for_parquet(df):
    """
    Return a copy of ``df`` whose object columns are uniformly typed.

    Columns holding list/dict values (JSON/JSONB from read_sql or Get API, where
    rows in one column need not share a shape) become their JSON text. Columns
    mixing scalar kinds - a numeric column carrying "s"/"na" placeholders is the
    common case - become text. Nulls are preserved either way, so a downstream
    Cleaning or Schema Editor node can still coerce the column to a real number
    and decide what the placeholders should mean.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype != object:
            continue
        values = df[col]
        kinds = {_value_kind(v) for v in values if not _is_null(v)}
        if "json" in kinds:
            df[col] = values.apply(_to_json_text)
        elif len(kinds) > 1:
            df[col] = values.apply(lambda v: None if _is_null(v) else str(v))
    return df


PARQUET_COLLECTION_NAME = "Parquet"


def get_parquet_collection():
    """The Wagtail collection every node's parquet artifact is filed under.

    Collection is a treebeard MP_Node, so a missing one has to be added as a
    child of the root — ``Collection.objects.get_or_create(name=...)`` builds a
    row with no ``path``/``depth`` and the insert fails the not-null
    constraint. Nothing seeds this collection in a migration, so on a fresh
    install the first node to run is the one that has to create it.
    """
    from wagtail.models import Collection

    existing = Collection.objects.filter(name=PARQUET_COLLECTION_NAME).first()
    if existing is not None:
        return existing
    return Collection.get_first_root_node().add_child(name=PARQUET_COLLECTION_NAME)


def dataframe_to_parquet_buffer(df):
    """Sanitize ``df`` and write it to a rewound in-memory parquet buffer."""
    safe_df = sanitize_for_parquet(df)
    buffer = io.BytesIO()
    try:
        safe_df.to_parquet(buffer, index=False, engine="pyarrow")
    except Exception as exc:
        # Sanitizing handles the mixed-value cases; anything left is a column
        # pyarrow has no mapping for at all, so name it instead of surfacing
        # pyarrow's "Expected bytes, got a 'int' object" phrasing to the user.
        leftover = mixed_type_columns(safe_df)
        detail = f" Check these columns: {', '.join(map(str, leftover))}." if leftover else ""
        raise ValueError(
            f"This table could not be saved because of an unsupported column type.{detail} "
            f"({exc})"
        )
    buffer.seek(0)
    return buffer
