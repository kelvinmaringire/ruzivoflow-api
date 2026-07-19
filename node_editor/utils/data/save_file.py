import io
import re

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

VALID_FORMATS = {'json', 'csv', 'excel'}
EXTENSIONS = {'json': '.json', 'csv': '.csv', 'excel': '.xlsx'}
DATA_DOCUMENTS_COLLECTION_ID = 4


def _resolve_file_stem(form_data, node_item):
    """Return a safe filename stem from form_data or fall back to the node html_id."""
    raw = (form_data.get('file_name') or form_data.get('filename') or '').strip()
    if raw:
        for ext in EXTENSIONS.values():
            if raw.lower().endswith(ext):
                raw = raw[: -len(ext)]
                break
        stem = re.sub(r'[^\w.\- ]+', '', raw).strip().strip('.')
        if stem:
            return stem
    return node_item.html_id


def _resolve_existing_document(node_item, collection):
    """
    Reuse this node's own previous export on re-apply, so repeated saves replace
    the same document instead of piling up duplicates. Only ever matched by the
    file_id this node itself recorded on a prior run — never by title alone.
    Matching by title against the collection is unsafe: it can silently adopt
    (and then overwrite) an unrelated pre-existing document, including a document
    the user uploaded, just because its title happens to match the chosen file name.
    """
    response = node_item.response_data or {}
    file_id = response.get('file_id')
    if file_id:
        return Document.objects.filter(id=file_id, collection=collection).first()
    return None


def _empty_init_response(message):
    return {
        'html_table': '',
        'stats': {'rows': 0, 'columns': 0, 'column_names': []},
        'file_id': None,
        'message': message,
    }


def _node_parquet_response(df, form_data, parquet_doc, *, file_id=None):
    return {
        **table_preview_payload(df, form_data),
        'stats': {
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': list(df.columns),
        },
        'parquet_file_id': parquet_doc.id,
        'parquet_file_url': parquet_doc.file.url,
        'parquet_file_title': parquet_doc.title,
        'file_id': file_id,
    }


def init_save_file_from_parent(node_item):
    """On connection: copy parent's parquet to this node and set preview."""
    if not node_item.parent:
        return _empty_init_response('No parent connected.')

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get('parquet_file_id')
    if parquet_file_id is None:
        return _empty_init_response('Run the parent node first.')

    try:
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist:
        return _empty_init_response('Parent parquet document not found.')

    with parquet_doc.file.open(mode='rb') as f:
        df = pd.read_parquet(f)

    out_doc = persist_node_parquet(node_item, df)
    return _node_parquet_response(df, node_item.formData, out_doc, file_id=None)


def save_file(form_data):
    """
    Read from this node's own parquet file (or parent's if not yet initialized),
    convert to JSON/CSV/Excel (format from frontend), save to collection_id=4.
    One file per node (replace when format changes).
    """
    try:
        node_item_id = form_data.get('node_item_id')
        format_key = form_data.get('format', '').lower().strip()

        if format_key not in VALID_FORMATS:
            raise ValueError(
                f'Invalid format "{format_key}". Choose json, csv, or excel.'
            )

        node_item = NodeItem.objects.get(id=node_item_id)

        parquet_file_id = None
        if node_item.response_data:
            parquet_file_id = node_item.response_data.get('parquet_file_id')
        if parquet_file_id is None and node_item.parent:
            parent_response = node_item.parent.response_data or {}
            parquet_file_id = parent_response.get('parquet_file_id')
        if parquet_file_id is None:
            raise ValueError(
                'No input data. Connect this node to a data source and run the parent node first.'
            )

        parquet_doc = Document.objects.get(id=parquet_file_id)
        with parquet_doc.file.open(mode='rb') as f:
            df = pd.read_parquet(f)

        ext = EXTENSIONS[format_key]
        file_stem = _resolve_file_stem(form_data, node_item)
        filename = f'{file_stem}{ext}'

        if format_key == 'json':
            content_str = df.to_json(orient='records')
            file_content = ContentFile(content_str.encode('utf-8'), name=filename)
        elif format_key == 'csv':
            content_str = df.to_csv(index=False)
            file_content = ContentFile(content_str.encode('utf-8'), name=filename)
        else:
            buffer = io.BytesIO()
            df.to_excel(buffer, index=False, engine='openpyxl')
            buffer.seek(0)
            file_content = ContentFile(buffer.read(), name=filename)

        collection = Collection.objects.get(id=DATA_DOCUMENTS_COLLECTION_ID)
        existing_doc = _resolve_existing_document(node_item, collection)

        if existing_doc:
            if existing_doc.title != file_stem:
                existing_doc.title = file_stem
            existing_doc.file.save(filename, file_content, save=True)
            existing_doc.save()
            document = existing_doc
        else:
            document = Document.objects.create(
                title=file_stem,
                file=file_content,
                collection=collection,
            )

        updated_form = dict(node_item.formData or {})
        updated_form['node_item_id'] = node_item_id
        updated_form['format'] = format_key
        updated_form['file_name'] = file_stem
        node_item.formData = updated_form
        node_item.save(update_fields=['formData'])

        return {
            **table_preview_payload(df, form_data),
            'stats': {
                'rows': len(df),
                'columns': len(df.columns),
                'column_names': list(df.columns),
            },
            'file_id': document.id,
            'file_url': document.file.url,
            'file_title': document.title,
            'file_name': file_stem,
        }

    except Document.DoesNotExist:
        raise ValueError(f'Document with id {parquet_file_id} does not exist.')
    except NodeItem.DoesNotExist:
        raise ValueError(f'NodeItem with id {node_item_id} does not exist.')
    except Collection.DoesNotExist:
        raise ValueError('Collection with id 4 does not exist.')
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f'An error occurred: {e}') from e
