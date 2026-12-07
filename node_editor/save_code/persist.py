"""
Persist / delete Save Code Wagtail Document artifacts.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Set

from node_editor.save_code.constants import CODE_NB_SUFFIX, CODE_PY_SUFFIX, CODE_REQ_SUFFIX


def get_exports_collection():
    from wagtail.models import Collection

    for name in ("CodeExports", "Models"):
        collection = Collection.objects.filter(name=name).first()
        if collection is not None:
            return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    try:
        return root.add_child(name="CodeExports")
    except Exception:
        fallback = Collection.objects.filter(name="Parquet").first()
        if fallback is not None:
            return fallback
        raise RuntimeError("Could not resolve a Wagtail collection for code artifacts.")


def sanitize_export_stem(raw: Any, *, fallback: str = "workflow_export") -> str:
    """Normalize export_name to a safe document stem (matches frontend slug)."""
    text = str(raw or "").strip()
    slug = re.sub(r"[^\w.-]+", "_", text).strip("._")
    return slug or fallback


def node_doc_title(node_item, suffix: str) -> str:
    return f"{node_item.html_id}{suffix}"


def workflow_doc_title(workflow, suffix: str) -> str:
    """Legacy fixed titles (pre export-name naming)."""
    return f"wf_{workflow.id}{suffix}"


def workflow_export_filenames(export_name: str, *, workflow_id: Any = None) -> Dict[str, str]:
    """
    User-facing document titles + filenames from export_name.

    Examples for export_name='zzz':
      python → zzz.py
      notebook → zzz.ipynb
      requirements → requirements.txt
    """
    fallback = f"workflow_{workflow_id}" if workflow_id is not None else "workflow_export"
    stem = sanitize_export_stem(export_name, fallback=fallback)
    return {
        "python": f"{stem}.py",
        "notebook": f"{stem}.ipynb",
        "requirements": "requirements.txt",
    }


def legacy_workflow_code_artifact_titles(workflow) -> Set[str]:
    return {
        workflow_doc_title(workflow, CODE_PY_SUFFIX),
        workflow_doc_title(workflow, CODE_NB_SUFFIX),
        workflow_doc_title(workflow, CODE_REQ_SUFFIX),
    }


def workflow_code_artifact_titles(workflow) -> Set[str]:
    """
    All known Save Code document titles for a workflow:
    legacy wf_* names + current/previous export_name filenames + response filenames.
    """
    titles = set(legacy_workflow_code_artifact_titles(workflow))
    try:
        from node_editor.save_code.node_item import find_workflow_save_code_node

        node_item = find_workflow_save_code_node(workflow)
    except Exception:
        node_item = None

    if node_item is None:
        return titles

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    export_name = form_data.get("export_name") or form_data.get("exportName")
    if export_name:
        names = workflow_export_filenames(export_name, workflow_id=workflow.id)
        titles.update(names.values())
        # Prior naming used "{stem}_requirements.txt"; keep cleanup compatible.
        stem = sanitize_export_stem(export_name, fallback=f"workflow_{workflow.id}")
        titles.add(f"{stem}_requirements.txt")

    response_data = node_item.response_data if isinstance(node_item.response_data, dict) else {}
    filenames = response_data.get("filenames") if isinstance(response_data.get("filenames"), dict) else {}
    for value in filenames.values():
        if value:
            titles.add(str(value))
    for key in ("file_title",):
        if response_data.get(key):
            titles.add(str(response_data[key]))

    return titles


def workflow_code_artifact_ids(workflow) -> Set[int]:
    """Document PKs stored on the hidden save_code NodeItem response_data."""
    try:
        from node_editor.save_code.node_item import find_workflow_save_code_node

        node_item = find_workflow_save_code_node(workflow)
    except Exception:
        return set()

    if node_item is None or not isinstance(node_item.response_data, dict):
        return set()

    rd = node_item.response_data
    ids: Set[int] = set()
    for key in (
        "python_file_id",
        "notebook_file_id",
        "requirements_file_id",
        "file_id",
    ):
        raw = rd.get(key)
        if raw is None:
            continue
        try:
            ids.add(int(raw))
        except (TypeError, ValueError):
            continue
    return ids


def persist_document_by_title(*, title: str, content: bytes, filename: Optional[str] = None):
    """
    Upsert a Wagtail Document by title.

    ``filename`` defaults to ``title`` (title should already include the extension
    for export-name naming, e.g. ``zzz.py``).
    """
    from django.core.files.base import ContentFile
    from wagtail.documents.models import Document

    collection = get_exports_collection()
    file_name = filename or title
    existing = Document.objects.filter(title=title).first()
    file_content = ContentFile(content, name=file_name)
    if existing:
        existing.collection = collection
        existing.file.save(file_name, file_content, save=True)
        existing.save(update_fields=["collection"])
        return existing
    return Document.objects.create(title=title, file=file_content, collection=collection)


def persist_document(
    owner,
    *,
    suffix: str,
    ext: str,
    content: bytes,
    scope: str = "node",
    title: Optional[str] = None,
    filename: Optional[str] = None,
):
    """
    Persist an export artifact.

    scope="node" → title = {html_id}{suffix} (filename title+ext)
    scope="workflow" → prefer explicit title/filename (export_name based);
                       legacy fallback wf_{id}{suffix}
    """
    if title:
        return persist_document_by_title(title=title, content=content, filename=filename or title)

    if scope == "workflow":
        doc_title = workflow_doc_title(owner, suffix)
        return persist_document_by_title(
            title=doc_title,
            content=content,
            filename=f"{doc_title}{ext}",
        )

    doc_title = node_doc_title(owner, suffix)
    return persist_document_by_title(
        title=doc_title,
        content=content,
        filename=f"{doc_title}{ext}",
    )


def delete_save_code_artifacts(node_item) -> None:
    from wagtail.documents.models import Document

    titles = [
        node_doc_title(node_item, CODE_PY_SUFFIX),
        node_doc_title(node_item, CODE_NB_SUFFIX),
        node_doc_title(node_item, CODE_REQ_SUFFIX),
    ]
    Document.objects.filter(title__in=titles).delete()


def delete_workflow_save_code_artifacts(workflow) -> None:
    """Remove legacy + export-name docs and any ids stored on the NodeItem."""
    from wagtail.documents.models import Document

    titles = workflow_code_artifact_titles(workflow)
    ids = workflow_code_artifact_ids(workflow)
    if titles:
        Document.objects.filter(title__in=titles).delete()
    if ids:
        Document.objects.filter(id__in=ids).delete()
