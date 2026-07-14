import io
import json

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)


def response_data_to_dataframe(response_data):
    """Convert a saved Get API response body into a tabular DataFrame."""
    if isinstance(response_data, str):
        response_data = json.loads(response_data) if response_data.strip() else []

    if isinstance(response_data, list):
        return pd.json_normalize(response_data)

    if isinstance(response_data, dict):
        return pd.json_normalize(response_data)

    return pd.DataFrame({"value": [response_data]})


def persist_node_parquet(node_item, df):
    """Write a DataFrame to this node's Parquet Wagtail document."""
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


# Aliases used by rest_api.
_response_data_to_dataframe = response_data_to_dataframe
_persist_parquet = persist_node_parquet


def get_api(form_data):
    """
    Save the Get API node's response body as this node's parquet document so it
    can feed downstream nodes like the other source nodes.
    """
    try:
        # 1. Resolve node and saved HTTP response
        node_item_id = form_data.get("node_item_id")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")

        response = form_data.get("response") or {}
        if "data" not in response:
            raise ValueError("No API response data found. Run the API request first.")

        node_item = NodeItem.objects.get(id=node_item_id)

        # 2. Convert response body to DataFrame
        df = response_data_to_dataframe(response.get("data"))

        # 3. Persist Parquet document for downstream nodes
        parquet_doc = persist_node_parquet(node_item, df)

        # 4. Return DataFrame preview and document info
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
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.")
    except json.JSONDecodeError:
        raise ValueError("The API response data is not valid JSON.")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
