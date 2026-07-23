import io
import json
import time

import pandas as pd
import requests
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

REQUEST_TIMEOUT_MS = 30_000


def response_data_to_dataframe(response_data):
    """Convert a saved Get API response body into a tabular DataFrame."""
    if isinstance(response_data, str):
        response_data = json.loads(response_data) if response_data.strip() else []

    if isinstance(response_data, list):
        return pd.json_normalize(response_data)

    if isinstance(response_data, dict):
        return pd.json_normalize(response_data)

    return pd.DataFrame({"value": [response_data]})


def _sanitize_for_parquet(df):
    """
    JSON/JSONB source columns (e.g. from read_sql) come back from psycopg2 as
    Python dict/list/scalar objects per row, with no guarantee every row in a
    column is the same shape — pyarrow's type inference cannot mix list and
    non-list values in one column and raises ArrowInvalid. Any column with at
    least one list/dict value is flattened to its JSON text representation,
    which pyarrow (and every downstream consumer of the parquet output) can
    always handle as a plain string column.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype != object:
            continue
        values = df[col]
        if not values.apply(lambda v: isinstance(v, (list, dict))).any():
            continue
        df[col] = values.apply(
            lambda v: v if v is None else (v if isinstance(v, str) else json.dumps(v, default=str))
        )
    return df


def persist_node_parquet(node_item, df):
    """Write a DataFrame to this node's Parquet Wagtail document."""
    df = _sanitize_for_parquet(df)
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    # Collection is a treebeard tree node (path/depth/numchild) — plain
    # .objects.get_or_create() bypasses add_child() and leaves those columns
    # unset, which fails a NOT NULL constraint the very first time this runs
    # against a database with no pre-existing "Parquet" collection.
    collection = Collection.objects.filter(name="Parquet").first()
    if collection is None:
        collection = Collection.get_first_root_node().add_child(name="Parquet")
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


# Aliases used by rest_api.
_response_data_to_dataframe = response_data_to_dataframe
_persist_parquet = persist_node_parquet


def _parse_response_body(response: requests.Response):
    try:
        return response.json()
    except ValueError:
        return response.text


def _build_get_request_kwargs(form_data: dict) -> dict:
    """Build a GET request from the same formData shape GetApi.vue saves."""
    from node_editor.utils.miscellaneous.rest_api import (
        _apply_auth,
        _coerce_list,
        _pairs_to_dict,
        _validate_url,
    )

    url = _validate_url(form_data.get("url"))
    from node_editor.utils.http_loopback import rewrite_loopback_url

    url = rewrite_loopback_url(url)
    headers = _pairs_to_dict(_coerce_list(form_data.get("headers")))
    params = _pairs_to_dict(
        form_data.get("queryParams") or form_data.get("query_params") or []
    )
    _apply_auth(form_data, headers, params)

    return {
        "method": "GET",
        "url": url,
        "headers": headers,
        "params": params or None,
        "timeout": REQUEST_TIMEOUT_MS / 1000,
        "allow_redirects": True,
    }


def _execute_http_get(form_data: dict) -> dict:
    kwargs = _build_get_request_kwargs(form_data)
    method = kwargs.pop("method")
    url = kwargs.pop("url")
    start = time.perf_counter()
    response = requests.request(method, url, **kwargs)
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return {
        "status": response.status_code,
        "statusText": response.reason or "",
        "headers": dict(response.headers),
        "data": _parse_response_body(response),
        "time": elapsed_ms,
    }


def _persist_response_snapshot(node_item: NodeItem, http_response: dict) -> None:
    """Keep formData.response in sync so panel + next save see the live fetch."""
    form_data = dict(node_item.formData or {})
    form_data["response"] = http_response
    form_data["node_item_id"] = node_item.id
    node_item.formData = form_data
    node_item.save(update_fields=["formData", "updated"])


def get_api(form_data):
    """
    Persist Get API response body as this node's parquet for downstream nodes.

    Manual Apply: Vue fetches in the browser and sends ``response`` in formData.
    Workflow Run / Schedule: set ``execute_request=True`` to re-fetch server-side
    from saved url/auth/headers/queryParams so scheduled runs get fresh rows.
    """
    try:
        node_item_id = form_data.get("node_item_id")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")

        node_item = NodeItem.objects.get(id=node_item_id)

        response = form_data.get("response") or {}
        if isinstance(response, str):
            try:
                response = json.loads(response)
            except json.JSONDecodeError:
                response = {}

        if form_data.get("execute_request"):
            if not form_data.get("url") and not (node_item.formData or {}).get("url"):
                raise ValueError("URL is required to execute Get API during a workflow run.")
            # Prefer live form_data; fall back to persisted config on the node.
            exec_form = dict(node_item.formData or {})
            exec_form.update({k: v for k, v in form_data.items() if v is not None})
            response = _execute_http_get(exec_form)
            _persist_response_snapshot(node_item, response)
        elif "data" not in response:
            raise ValueError("No API response data found. Run the API request first.")

        status = response.get("status")
        if status == 0 or (isinstance(status, int) and status >= 400):
            message = response.get("data") or response.get("statusText") or "Request failed"
            return {
                "pipeline_status": "error",
                "status": status,
                "statusText": response.get("statusText", ""),
                "message": str(message),
                "time": response.get("time"),
                "error": f"Get API request failed ({status}): {message}",
            }

        df = response_data_to_dataframe(response.get("data"))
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
            "status": response.get("status"),
            "statusText": response.get("statusText", ""),
            "headers": response.get("headers", {}),
            "time": response.get("time"),
        }

    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except requests.RequestException as exc:
        raise RuntimeError(f"HTTP request failed: {exc}") from exc
    except json.JSONDecodeError:
        raise ValueError("The API response data is not valid JSON.")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
