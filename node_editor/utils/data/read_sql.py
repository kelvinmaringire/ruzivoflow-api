from urllib.parse import urlparse

import pandas as pd
import sqlalchemy
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.http_loopback import rewrite_loopback_host
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_DRIVERS = {
    "postgresql": "postgresql+psycopg2",
    "mysql": "mysql+pymysql",
}
_DEFAULT_PORTS = {
    "postgresql": 5432,
    "mysql": 3306,
}


def _parse_host(raw_host):
    """
    Accept a bare hostname/IP ("localhost", "176.80.56.100"), a "host:port"
    pair ("localhost:8000"), or a full URL ("https://ruzivoflow.com/") in the
    Host field, and split it into (hostname, port). port is None when the
    input didn't specify one.
    """
    raw = (raw_host or "").strip()
    if not raw:
        return "", None

    # urlparse only recognizes host:port/hostname when a "//" authority
    # marker is present — bare inputs like "localhost:8000" get treated as
    # scheme:path otherwise, so add one when the caller didn't.
    candidate = raw if "//" in raw else f"//{raw}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return raw, None

    return (parsed.hostname or raw), parsed.port


def _build_engine(form_data):
    db_type = (form_data.get("db_type") or "").strip().lower()
    drivername = _DRIVERS.get(db_type)
    if not drivername:
        raise ValueError(
            f'Unsupported db_type "{db_type}". Expected one of: {", ".join(_DRIVERS)}.'
        )

    host, embedded_port = _parse_host(form_data.get("host"))
    host = rewrite_loopback_host(host)
    database = (form_data.get("database") or "").strip()
    username = (form_data.get("username") or "").strip()
    if not host or not database or not username:
        raise ValueError("host, database, and username are required.")

    # A port embedded in the Host field (e.g. "localhost:8000") is more
    # specific than the standalone Port field, so it wins when present.
    port = embedded_port or form_data.get("port") or _DEFAULT_PORTS[db_type]

    url = URL.create(
        drivername=drivername,
        username=username,
        password=form_data.get("password") or None,
        host=host,
        port=int(port),
        database=database,
    )
    return create_engine(url)


def list_tables(form_data):
    """
    Connect using the given connection details and return every table in
    the database, with each table's columns and data types when available.

    Used by the node panel to let the user pick a table instead of writing
    a query by hand — deliberately separate from read_sql() itself, since
    listing tables doesn't need a node_item/query and shouldn't touch the
    node's persisted response_data.
    """
    engine = _build_engine(form_data)
    try:
        inspector = sqlalchemy.inspect(engine)
        tables = []
        for name in inspector.get_table_names():
            columns = []
            try:
                columns = [
                    {"name": col["name"], "type": str(col["type"])}
                    for col in inspector.get_columns(name)
                ]
            except sqlalchemy.exc.SQLAlchemyError:
                pass
            tables.append({"name": name, "columns": columns})
        return {"tables": tables}
    finally:
        engine.dispose()


def read_sql(form_data):
    try:
        node_item_id = form_data.get("node_item_id")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")
        node_item = NodeItem.objects.get(id=node_item_id)

        query = (form_data.get("query") or "").strip()
        table = (form_data.get("table") or "").strip()
        if not query and not table:
            raise ValueError("query or table is required.")

        engine = _build_engine(form_data)
        try:
            # An explicit query always wins over a selected table — the user
            # can leave a stale table selection in formData after switching
            # to a custom query without it silently taking over again.
            if query:
                df = pd.read_sql(query, con=engine)
            else:
                df = pd.read_sql_table(table, con=engine)
        except sqlalchemy.exc.SQLAlchemyError as exc:
            return {
                "pipeline_status": "error",
                "message": str(exc),
                "error": f"SQL query failed: {exc}",
            }
        finally:
            engine.dispose()

        parquet_doc = persist_node_parquet(node_item, df)

        preview_max_rows = resolve_preview_max_rows(form_data)
        plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

        return {
            "plotly_figure": plotly_figure,
            "figure": plotly_figure,
            "preview_max_rows": preview_max_rows,
            "max_rows": preview_max_rows,
            "stats": {
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "column_names": list(df.columns),
            },
            "parquet_file_id": parquet_doc.id,
            "parquet_file_url": parquet_doc.file.url,
            "parquet_file_title": parquet_doc.title,
            "db_type": form_data.get("db_type"),
            "host": form_data.get("host"),
            "database": form_data.get("database"),
        }

    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
