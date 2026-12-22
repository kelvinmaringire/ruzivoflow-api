"""Django models for the documentation RAG (PostgreSQL + pgvector).

* ``RagDocument``: one row per Markdown file, with the SHA-256 of its
  contents, so ``ingest.py`` can skip files that have not changed.
* ``RagChunk``: one row per section of a file, with its text, metadata,
  Gemini embedding and a full-text ``tsvector`` (kept up to date by
  PostgreSQL) used for the keyword half of the hybrid search in
  ``retrieve.py``.

``node_editor/models.py`` imports both, so Django finds them and their tables
are created by ``manage.py migrate``.
"""
from __future__ import annotations

import os

from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVector, SearchVectorField
from django.db import models
from pgvector.django import HnswIndex, VectorField

EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = 1536
SEARCH_CONFIG = "english"  # PostgreSQL text search configuration


class RagDocument(models.Model):
    id = models.AutoField(primary_key=True)
    source_path = models.TextField(unique=True, help_text="e.g. node-reference/filter.md")
    url = models.TextField(help_text="Site path, e.g. /documentation/node-reference/filter/")
    title = models.TextField()
    description = models.TextField(default="", blank=True)
    section = models.TextField()
    doc_type = models.TextField(default="guide")
    category = models.TextField(default="", blank=True)
    content_hash = models.CharField(max_length=64, help_text="SHA-256 of the whole file")
    pipeline_version = models.TextField(help_text="Chunking/embedding settings it was indexed with")
    indexed_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "rag_documents"

    def __str__(self):
        return self.source_path


class RagChunk(models.Model):
    id = models.AutoField(primary_key=True)
    # No index of its own: the unique constraint below already starts with document.
    document = models.ForeignKey(RagDocument, on_delete=models.CASCADE, related_name="chunks", db_index=False)
    chunk_index = models.IntegerField()
    heading = models.TextField(help_text='e.g. "Filter > Settings"')
    anchor = models.TextField(default="", blank=True, help_text="HTML id of the ## heading, for deep links")
    content = models.TextField(help_text="Markdown, as written in the docs")
    chunk_hash = models.CharField(max_length=64, help_text="SHA-256 of the embedded text + model settings")
    embedding = VectorField(dimensions=EMBEDDING_DIM)
    tsv = models.GeneratedField(
        expression=(
            SearchVector("heading", weight="A", config=SEARCH_CONFIG)
            + SearchVector("content", weight="B", config=SEARCH_CONFIG)
        ),
        output_field=SearchVectorField(),
        db_persist=True,
    )

    class Meta:
        db_table = "rag_chunks"
        constraints = [
            models.UniqueConstraint(
                fields=["document", "chunk_index"], name="rag_chunks_document_id_chunk_index_key"
            ),
        ]
        indexes = [
            HnswIndex(name="rag_chunks_embedding_hnsw", fields=["embedding"], opclasses=["vector_cosine_ops"]),
            GinIndex(name="rag_chunks_tsv_gin", fields=["tsv"]),
            models.Index(name="rag_chunks_chunk_hash", fields=["chunk_hash"]),
        ]

    def __str__(self):
        return self.heading
