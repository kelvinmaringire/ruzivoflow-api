import json
import io
import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection
from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)
from node_editor.utils.parquet_io import get_parquet_collection


def _is_column_oriented(data):
    """True for {"col": [v1, v2, ...], ...} where every column has the same length."""
    if not data or not all(isinstance(v, list) for v in data.values()):
        return False
    return len({len(v) for v in data.values()}) == 1


def _nested_to_json_text(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def json_to_dataframe(json_data):
    """Turn any parsed JSON value into a DataFrame.

    - list of records / values  -> one row per item
    - column-oriented object    -> one row per index (equal-length lists)
    - any other object          -> a single row; nested objects become dotted
                                   columns, lists stay as JSON text
    - scalar                    -> a single "value" cell
    """
    if isinstance(json_data, list):
        return pd.DataFrame(json_data)
    if isinstance(json_data, dict):
        if _is_column_oriented(json_data):
            return pd.DataFrame(json_data)
        df = pd.json_normalize(json_data)
        # Lists (and empty objects) cannot always be stored in Parquet as-is;
        # keep them as JSON text, which the Flatten node can still expand.
        for column in df.columns:
            if df[column].dtype == object:
                df[column] = df[column].map(_nested_to_json_text)
        return df
    return pd.DataFrame([{"value": json_data}])


def read_json(form_data):
    try:
        # 1. Get the original Wagtail document
        document_id = form_data.get("file_id")
        original_doc = Document.objects.get(id=document_id)

        # 2. Load JSON content into DataFrame
        with original_doc.file.open(mode='r') as f:
            json_data = json.load(f)
        df = json_to_dataframe(json_data)

        # 3. Convert DataFrame to in-memory Parquet
        parquet_buffer = io.BytesIO()
        df.to_parquet(parquet_buffer, index=False, engine='pyarrow')
        parquet_buffer.seek(0)

        # 4. Get or create "Parquet" collection
        collection = get_parquet_collection()

        # 5. Get NodeItem
        node_item_id = form_data.get("node_item_id")
        node_item = NodeItem.objects.get(id=node_item_id)
        parquet_filename = f"{node_item.html_id}.parquet"

        # 6. Check if a Document with this node already exists
        existing_doc = Document.objects.filter(
            title=node_item.html_id,
            collection=collection
        ).first()

        # 7. Create a Django file from the Parquet buffer
        parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

        if existing_doc:
            # Update existing document (replace file)
            existing_doc.file.save(parquet_filename, parquet_file, save=True)
            parquet_doc = existing_doc
        else:
            # Create new document
            parquet_doc = Document.objects.create(
                title=node_item.html_id,
                file=parquet_file,
                collection=collection
            )

        # 8. Return DataFrame preview and document info
        preview_max_rows = resolve_preview_max_rows(form_data)
        plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

        return {
            'plotly_figure': plotly_figure,
            'figure': plotly_figure,
            'preview_max_rows': preview_max_rows,
            'max_rows': preview_max_rows,
            'stats': {
                'rows': int(len(df)),
                'columns': int(len(df.columns)),
                'column_names': list(df.columns)
            },
            'parquet_file_id': parquet_doc.id,
            'parquet_file_url': parquet_doc.file.url,
            'parquet_file_title': parquet_doc.title
        }

    except Document.DoesNotExist:
        raise ValueError(f"Document with id {document_id} does not exist.")
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.")
    except json.JSONDecodeError:
        raise ValueError("The file is not a valid JSON.")
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}")
