"""Duplicate a canvas node item and clone its Wagtail artifact documents."""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, Optional, Set

from django.core.files.base import ContentFile
from django.db import transaction
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.document_artifacts import (
    _OUTPUT_DOCUMENT_ID_KEYS,
    _coerce_int,
    artifact_titles_for_node,
    output_document_ids_from_payload,
)

_STYLE_OFFSET_PX = 40


def _duplicate_display_name(name: str, *, max_len: int = 20) -> str:
    base = (name or 'Node').strip() or 'Node'
    suffix = ' copy'
    if len(base) + len(suffix) <= max_len:
        return f'{base}{suffix}'
    trim = max(max_len - len(suffix), 1)
    return f'{base[:trim].rstrip()}{suffix}'


def _new_html_id(source: NodeItem) -> str:
    return f'{source.original_id}{int(time.time() * 1000)}'


def _offset_style_object(style_object: Any) -> dict:
    if not style_object or not isinstance(style_object, dict):
        return {
            'left': f'{_STYLE_OFFSET_PX}px',
            'top': f'{_STYLE_OFFSET_PX}px',
        }
    out = copy.deepcopy(style_object)
    for key, delta in (('left', _STYLE_OFFSET_PX), ('top', _STYLE_OFFSET_PX)):
        val = out.get(key)
        if not isinstance(val, str) or not val.endswith('px'):
            continue
        try:
            num = int(float(val[:-2].strip()))
            out[key] = f'{num + delta}px'
        except ValueError:
            pass
    return out


def _title_for_clone(old_title: str, old_html_id: str, new_html_id: str) -> str:
    if old_title == old_html_id:
        return new_html_id
    if old_title.startswith(old_html_id):
        return new_html_id + old_title[len(old_html_id):]
    return new_html_id


def _clone_wagtail_document(source_doc: Document, new_title: str) -> Document:
    source_doc.file.open('rb')
    try:
        content = source_doc.file.read()
    finally:
        source_doc.file.close()

    filename = source_doc.file.name.split('/')[-1] if source_doc.file.name else new_title
    return Document.objects.create(
        title=new_title,
        file=ContentFile(content, name=filename),
        collection=source_doc.collection,
    )


def _clone_node_documents(
    source: NodeItem,
    new_html_id: str,
) -> Dict[int, int]:
    id_map: Dict[int, int] = {}
    seen_ids: Set[int] = set()

    titles = artifact_titles_for_node(source)
    for doc in Document.objects.filter(title__in=titles):
        if doc.id in seen_ids:
            continue
        seen_ids.add(doc.id)
        new_title = _title_for_clone(doc.title, source.html_id, new_html_id)
        cloned = _clone_wagtail_document(doc, new_title)
        id_map[doc.id] = cloned.id

    for doc_id in output_document_ids_from_payload(source.response_data):
        if doc_id in id_map or doc_id in seen_ids:
            continue
        try:
            doc = Document.objects.get(id=doc_id)
        except Document.DoesNotExist:
            continue
        seen_ids.add(doc_id)
        new_title = _title_for_clone(doc.title, source.html_id, new_html_id)
        cloned = _clone_wagtail_document(doc, new_title)
        id_map[doc.id] = cloned.id

    return id_map


def _remap_payload(
    payload: Any,
    id_map: Dict[int, int],
    old_html_id: str,
    new_html_id: str,
) -> Any:
    if isinstance(payload, dict):
        out: Dict[str, Any] = {}
        for key, value in payload.items():
            if key in _OUTPUT_DOCUMENT_ID_KEYS:
                doc_id = _coerce_int(value)
                if doc_id is not None and doc_id in id_map:
                    out[key] = id_map[doc_id]
                else:
                    out[key] = copy.deepcopy(value)
            elif key == 'parquet_file_title' and isinstance(value, str):
                out[key] = value.replace(old_html_id, new_html_id)
            elif key.endswith('_url') and isinstance(value, str):
                out[key] = value.replace(old_html_id, new_html_id)
            elif isinstance(value, (dict, list)):
                out[key] = _remap_payload(value, id_map, old_html_id, new_html_id)
            else:
                out[key] = value
        return out
    if isinstance(payload, list):
        return [_remap_payload(item, id_map, old_html_id, new_html_id) for item in payload]
    return payload


def _duplicate_form_data(form_data: Any, new_node_item_id: int) -> Optional[dict]:
    if not isinstance(form_data, dict):
        return None
    cloned = copy.deepcopy(form_data)
    cloned['node_item_id'] = new_node_item_id
    return cloned


@transaction.atomic
def duplicate_node_item(source: NodeItem) -> NodeItem:
    new_html_id = _new_html_id(source)
    id_map = _clone_node_documents(source, new_html_id)

    duplicate = NodeItem.objects.create(
        parent=None,
        workflow=source.workflow,
        node=source.node,
        original_name=source.original_name,
        original_id=source.original_id,
        name=_duplicate_display_name(source.name),
        html_id=new_html_id,
        icon=source.icon,
        type=source.type,
        data_type=source.data_type,
        style_object=_offset_style_object(source.style_object),
        formData=None,
        response_data=None,
        edited=source.edited,
    )

    if isinstance(source.response_data, dict):
        duplicate.response_data = _remap_payload(
            source.response_data,
            id_map,
            source.html_id,
            new_html_id,
        )

    duplicate.formData = _duplicate_form_data(source.formData, duplicate.id)
    duplicate.save(update_fields=['formData', 'response_data'])
    return duplicate
