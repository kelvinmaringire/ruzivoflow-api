"""
Wagtail Document lifecycle for node editor artifacts.

Deletes parquet/model/preprocessor/code-export files when NodeItems or Workflows
are removed, and supports orphan cleanup in artifact collections.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Set

from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem, Workflow

# Document id keys stored on a node that point at internal artifacts (parquet/model/
# code-export files) this node produced and that are safe to auto-delete along with it.
#
# Deliberately EXCLUDES "file_id": that key is used both for a read node's uploaded
# source document (formData, never scanned here) and for save_file's exported
# document (response_data). Unlike parquet/model files, a save_file export lives in
# the same user-facing Documents collection as uploads and may even be a reused/
# overwritten copy of an uploaded document (see save_file._resolve_existing_document).
# It must never be auto-deleted just because its node was removed from the canvas —
# only an explicit delete from the Documents page should remove it.
_OUTPUT_DOCUMENT_ID_KEYS = frozenset({
    "parquet_file_id",
    "test_parquet_file_id",
    "model_file_id",
    "preprocessor_file_id",
    "clusterer_file_id",
    "python_file_id",
    "notebook_file_id",
    "requirements_file_id",
})

# Title suffixes appended to node html_id for stored artifacts.
_ARTIFACT_TITLE_SUFFIXES = (
    "",
    "_model",
    "_preprocessor",
    "_clusterer",
    "_test",
    "_code_py",
    "_code_notebook",
    "_code_requirements",
    # Legacy save_pipeline artifact suffixes (cleanup for older workflows)
    "_pipeline",
    "_pipeline_notebook",
    "_pipeline_code",
    "_pipeline_requirements",
    "_pipeline_export",
)

_READ_SOURCE_IDS = frozenset({"read_csv", "read_json", "read_excel", "text_loader"})

_ARTIFACT_COLLECTION_NAMES = frozenset({
    "Parquet",
    "Models",
    "Editor",
    "CodeExports",
})


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def artifact_titles_for_node(node_item: NodeItem) -> Set[str]:
    """Document titles owned by this node (html_id + known suffixes + internal-artifact titles).

    Deliberately excludes save_file's "file_title"/"file_name" (response_data) and
    "file_name"/"filename" (formData) — those name a user-facing exported document
    in the shared Documents collection, not an internal artifact, and this lookup
    has no collection scoping (delete_documents_by_titles matches by title across
    the whole Document table). Including them here previously meant a save_file
    export — or, worse, an uploaded document it had reused via a title collision in
    _resolve_existing_document — could be deleted just by deleting its node.
    """
    base = node_item.html_id
    titles = {f"{base}{suffix}" for suffix in _ARTIFACT_TITLE_SUFFIXES}
    response = node_item.response_data if isinstance(node_item.response_data, dict) else {}
    for key in ("clusterer_file_title", "model_file_title", "parquet_file_title"):
        title = response.get(key)
        if title:
            titles.add(str(title))
    return {t for t in titles if t}


def output_document_ids_from_payload(payload: Any) -> Set[int]:
    """Collect output document ids from response_data / nested dicts.

    When inherits_parent_data is set, parquet ids are references to an upstream
    node's file and must not be treated as owned artifacts for deletion.
    """
    found: Set[int] = set()
    if not isinstance(payload, dict):
        return found
    inherits_parent = bool(payload.get("inherits_parent_data"))
    for key, value in payload.items():
        if key in _OUTPUT_DOCUMENT_ID_KEYS:
            if inherits_parent and key in ("parquet_file_id", "test_parquet_file_id"):
                continue
            doc_id = _coerce_int(value)
            if doc_id is not None:
                found.add(doc_id)
        elif isinstance(value, dict):
            found.update(output_document_ids_from_payload(value))
    return found


def referenced_document_ids_for_node(node_item: NodeItem) -> Set[int]:
    """All document ids this node references (outputs + read-node input file_id)."""
    ids = output_document_ids_from_payload(node_item.response_data)
    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    if node_item.original_id in _READ_SOURCE_IDS:
        doc_id = _coerce_int(form_data.get("file_id"))
        if doc_id is not None:
            ids.add(doc_id)
    return ids


def delete_documents_by_ids(document_ids: Iterable[int]) -> int:
    ids = [i for i in set(document_ids) if i]
    if not ids:
        return 0
    deleted, _ = Document.objects.filter(id__in=ids).delete()
    return deleted


def delete_documents_by_titles(titles: Iterable[str]) -> int:
    title_list = [t for t in set(titles) if t]
    if not title_list:
        return 0
    deleted, _ = Document.objects.filter(title__in=title_list).delete()
    return deleted


def delete_node_item_artifacts(node_item: NodeItem) -> int:
    """
    Remove all Wagtail documents owned by this node.
    Does not delete user-uploaded source files (read_csv file_id in formData).
    """
    titles = artifact_titles_for_node(node_item)
    doc_ids = output_document_ids_from_payload(node_item.response_data)

    removed = delete_documents_by_titles(titles)
    removed += delete_documents_by_ids(doc_ids)
    return removed


def delete_workflow_artifacts(workflow: Workflow) -> int:
    """Remove all Wagtail documents produced by nodes in this workflow."""
    from node_editor.run_workflow.graph import delete_workflow_graph_documents
    from node_editor.save_code.persist import (
        workflow_code_artifact_ids,
        workflow_code_artifact_titles,
    )

    nodes = list(NodeItem.objects.filter(workflow=workflow))
    all_titles: Set[str] = set()
    all_ids: Set[int] = set()
    for node_item in nodes:
        all_titles.update(artifact_titles_for_node(node_item))
        all_ids.update(output_document_ids_from_payload(node_item.response_data))
    all_titles.update(workflow_code_artifact_titles(workflow))
    all_ids.update(workflow_code_artifact_ids(workflow))

    removed = delete_documents_by_titles(all_titles)
    removed += delete_documents_by_ids(all_ids)
    removed += delete_workflow_graph_documents(workflow)
    return removed


def collect_live_artifact_references() -> tuple[Set[int], Set[str]]:
    """Document ids and titles still referenced by any NodeItem."""
    from node_editor.run_workflow.graph import workflow_graph_document_title
    from node_editor.save_code.persist import (
        workflow_code_artifact_ids,
        workflow_code_artifact_titles,
    )

    doc_ids: Set[int] = set()
    titles: Set[str] = set()
    for node in NodeItem.objects.only("html_id", "original_id", "response_data", "formData"):
        titles.update(artifact_titles_for_node(node))
        doc_ids.update(referenced_document_ids_for_node(node))

    # Live Save Code exports + post-run graph snapshots
    for workflow in Workflow.objects.all().only("id", "name"):
        titles.update(workflow_code_artifact_titles(workflow))
        doc_ids.update(workflow_code_artifact_ids(workflow))
        titles.add(workflow_graph_document_title(workflow))
    return doc_ids, titles


def find_orphan_artifact_documents(
    *,
    collection_names: Optional[Set[str]] = None,
) -> Iterable[Document]:
    """
    Yield documents in artifact collections not referenced by any NodeItem.
    User uploads in other collections are ignored.
    """
    names = collection_names or _ARTIFACT_COLLECTION_NAMES
    live_ids, live_titles = collect_live_artifact_references()
    collection_ids = set(
        Collection.objects.filter(name__in=names).values_list("id", flat=True)
    )
    if not collection_ids:
        return []

    qs = Document.objects.filter(collection_id__in=collection_ids)
    orphans = []
    for doc in qs.iterator():
        if doc.id in live_ids:
            continue
        if doc.title in live_titles:
            continue
        orphans.append(doc)
    return orphans


def purge_orphan_artifact_documents(*, dry_run: bool = False) -> Dict[str, Any]:
    """Delete unreferenced documents from artifact collections."""
    orphans = list(find_orphan_artifact_documents())
    if dry_run:
        return {
            "dry_run": True,
            "orphan_count": len(orphans),
            "orphan_titles": [d.title for d in orphans[:100]],
        }

    orphan_ids = [d.id for d in orphans]
    deleted = delete_documents_by_ids(orphan_ids)
    return {
        "dry_run": False,
        "orphan_count": len(orphans),
        "deleted": deleted,
    }
