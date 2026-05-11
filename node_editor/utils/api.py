import io
import json

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem


def _response_data_to_dataframe(response_data):
    if isinstance(response_data, str):
        response_data = json.loads(response_data) if response_data.strip() else []

    if isinstance(response_data, list):
        return pd.json_normalize(response_data)

    if isinstance(response_data, dict):
        return pd.json_normalize(response_data)

    return pd.DataFrame({'value': [response_data]})


def _persist_parquet(node_item, df):
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine='pyarrow')
    parquet_buffer.seek(0)

    collection, _ = Collection.objects.get_or_create(name='Parquet')
    parquet_filename = f'{node_item.html_id}.parquet'

    existing_doc = Document.objects.filter(
        title=node_item.html_id,
        collection=collection
    ).first()

    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        return existing_doc

    return Document.objects.create(
        title=node_item.html_id,
        file=parquet_file,
        collection=collection
    )


def get_api(form_data):
    """
    Save the Get API node's response body as this node's own parquet document so it
    can feed downstream nodes like the other source nodes.
    """
    try:
        node_item_id = form_data.get('node_item_id')
        if node_item_id is None:
            raise ValueError('node_item_id is required.')

        response = form_data.get('response') or {}
        if 'data' not in response:
            raise ValueError('No API response data found. Run the API request first.')

        node_item = NodeItem.objects.get(id=node_item_id)
        df = _response_data_to_dataframe(response.get('data'))
        parquet_doc = _persist_parquet(node_item, df)

        return {
            'html_table': df.head().to_html(index=False),
            'stats': {
                'rows': len(df),
                'columns': len(df.columns),
                'column_names': list(df.columns)
            },
            'parquet_file_id': parquet_doc.id,
            'parquet_file_url': parquet_doc.file.url,
            'parquet_file_title': parquet_doc.title,
            'status': response.get('status'),
            'statusText': response.get('statusText', ''),
            'headers': response.get('headers', {}),
            'time': response.get('time')
        }

    except NodeItem.DoesNotExist:
        raise ValueError(f'NodeItem with id {node_item_id} does not exist.')
    except json.JSONDecodeError:
        raise ValueError('The API response data is not valid JSON.')
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f'An error occurred: {e}')


api = get_api
