"""
Write SQL node — push the upstream table into a PostgreSQL/MySQL table, then
read that whole destination table back as this node's own output.

The mirror image of Read SQL, and deliberately built on its connection code:
the same db_type/host/port/database/username/password fields, parsed by the
same _build_engine, and the same table-listing probe endpoint behind the
panel's picker.

Why the output is a re-read rather than the rows that were just written: the
destination table normally holds rows this run didn't send — append mode adds
one batch at a time to a table that already has history — so "the table" a
downstream Aggregation or chart should see is the table as it now stands in
the database, not this batch in isolation. After the write the node therefore
runs a full SELECT of the destination and publishes that as its parquet. Set
return_full_table=False to pass the written rows through unchanged instead
(cheaper, and the right choice against a very large destination table).

Writing is opt-in: nothing is sent to the database unless form_data carries
execute_write. Saving a node panel means PUTting its formData, which runs the
handler — and the panel does that for ordinary config edits and for the
preview row-count toggle. An append that ran on every such save would silently
duplicate rows. So the panel's "Write to Database" button sets the flag,
run_workflow's _prepare_form_data sets it for a workflow or scheduled run, and
every other save is config-only and preserves the previous output.
"""
from __future__ import annotations

import pandas as pd
import sqlalchemy

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet

# Private only in the sense of "not part of read_sql's node contract" — the
# connection half of that module is shared with this node on purpose, so the
# two stay identical (dialect drivers, default ports, and the host field's
# bare-host / "host:port" / full-URL parsing) instead of drifting apart.
from node_editor.utils.data.read_sql import _build_engine
from node_editor.utils.plotly_table import table_preview_payload

IF_EXISTS_MODES = ("append", "replace", "fail")

# Characters that can't appear in a table name we're willing to hand to
# SQLAlchemy. It quotes identifiers itself, so this is about giving a clear
# error for an obviously wrong value (a whole "INSERT INTO ..." statement
# pasted into the Table field is the one that actually happens) rather than
# about escaping.
_ILLEGAL_TABLE_CHARS = ';"\'`\n\r\t'


def normalize_if_exists(raw) -> str:
    """The pandas ``if_exists`` mode, defaulting to the non-destructive one."""
    mode = str(raw or "").strip().lower()
    if not mode:
        return "append"
    if mode not in IF_EXISTS_MODES:
        raise ValueError(
            f'Unsupported write mode "{raw}". Expected one of: {", ".join(IF_EXISTS_MODES)}.'
        )
    return mode


def resolve_table(form_data) -> str:
    """The destination table name, from either the picker or the free-text field."""
    table = str(form_data.get("table") or form_data.get("target_table") or "").strip()
    if not table:
        raise ValueError("table is required — pick or name the destination table.")
    if any(ch in table for ch in _ILLEGAL_TABLE_CHARS):
        raise ValueError(
            f'"{table}" is not a valid table name. Enter just the table name, not a SQL statement.'
        )
    return table


def _normalize_chunksize(raw):
    if raw in (None, ""):
        return None
    try:
        chunksize = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f'chunksize must be a whole number of rows, got "{raw}".')
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than 0.")
    return chunksize


def _wants_full_table(form_data) -> bool:
    value = form_data.get("return_full_table")
    if value is None:
        return True
    return bool(value)


def _upstream_dataframe(form_data) -> pd.DataFrame:
    """The parent node's table, via the loader every input-taking node uses."""
    from node_editor.utils.miscellaneous.python_code.node import _load_input_dataframe

    df, err = _load_input_dataframe(form_data)
    if err is not None:
        message = err.get("error") or err.get("message") or "Failed to load upstream data"
        raise ValueError(message)
    if df is None:
        raise ValueError(
            "No input data. Connect this node to a data source and run it first."
        )
    return df


def write_sql(form_data):
    """
    Write the upstream table to the configured database table and return the
    destination table as this node's output.

    Requires ``execute_write`` — any other save is config-only and returns
    ``preserve_previous_output`` so the last real result stays on the node.
    """
    try:
        node_item_id = form_data.get("node_item_id")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")

        if not form_data.get("execute_write"):
            return {"preserve_previous_output": True}

        node_item = NodeItem.objects.get(id=node_item_id)

        table = resolve_table(form_data)
        if_exists = normalize_if_exists(form_data.get("if_exists"))
        chunksize = _normalize_chunksize(form_data.get("chunksize"))

        df = _upstream_dataframe(form_data)

        engine = _build_engine(form_data)
        try:
            df.to_sql(
                table,
                con=engine,
                if_exists=if_exists,
                index=False,
                chunksize=chunksize,
            )
            out_df = pd.read_sql_table(table, con=engine) if _wants_full_table(form_data) else df
        except (sqlalchemy.exc.SQLAlchemyError, ValueError) as exc:
            # if_exists="fail" against an existing table raises a plain
            # ValueError from pandas, not a SQLAlchemyError — both are the
            # user's configuration being wrong about the destination, so both
            # surface inline in the panel instead of failing the whole run.
            return {
                "pipeline_status": "error",
                "message": str(exc),
                "error": f"SQL write failed: {exc}",
                "table": table,
                "if_exists": if_exists,
            }
        finally:
            engine.dispose()

        parquet_doc = persist_node_parquet(node_item, out_df)

        return {
            **table_preview_payload(out_df, form_data),
            "stats": {
                "rows": int(len(out_df)),
                "columns": int(len(out_df.columns)),
                "column_names": list(out_df.columns),
            },
            "parquet_file_id": parquet_doc.id,
            "parquet_file_url": parquet_doc.file.url,
            "parquet_file_title": parquet_doc.title,
            "rows_written": int(len(df)),
            "rows_in_table": int(len(out_df)),
            "table": table,
            "if_exists": if_exists,
            "returned_full_table": _wants_full_table(form_data),
            "db_type": form_data.get("db_type"),
            "host": form_data.get("host"),
            "database": form_data.get("database"),
            "message": f'Wrote {len(df)} row(s) to "{table}" ({if_exists}).',
        }

    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
