"""Index the Ruzivoflow Markdown documentation into pgvector.

Pipeline: load .md files -> chunk by ``##`` section -> embed with Gemini
(``gemini-embedding-001``, 1536 dims) -> store as ``RagDocument`` /
``RagChunk`` rows.

Indexing is incremental:

* every file is fingerprinted with SHA-256; a file whose hash (and pipeline
  version) matches the stored one is skipped without any API call;
* a changed file is re-chunked, but a chunk whose text is unchanged reuses
  the embedding already in the database, so only edited sections cost an
  embedding call;
* a file that no longer exists (or is no longer published) is removed.

Run from the project root (inside the ``web`` container)::

    python -m node_editor.ai_assistant.RAG.ingest           # incremental
    python -m node_editor.ai_assistant.RAG.ingest --full    # re-index everything
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml
from django.db import transaction
from google import genai
from google.genai import types
from markdown.extensions.toc import slugify

if __name__ == "__main__":  # run with ``python -m``: load Django before its models
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "ruzivoflow.settings.base")
    django.setup()

from documentation.repository import CONTENT_DIR, NODE_SECTION, plain_text

from .database import EMBEDDING_DIM, EMBEDDING_MODEL, RagChunk, RagDocument

# Bump when chunking or embedding settings change: every file is re-indexed.
PIPELINE_VERSION = f"v1:{EMBEDDING_MODEL}:{EMBEDDING_DIM}"

MAX_CHUNK_CHARS = 1800   # a section longer than this is split into parts
EMBED_BATCH_SIZE = 50

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_FENCE = re.compile(r"^\s*(```|~~~)")
_H1 = re.compile(r"^#\s+(.+?)\s*#*\s*$")
_H2 = re.compile(r"^##\s+(.+?)\s*#*\s*$")
_IMAGE_LINE = re.compile(r"^\s*!\[[^\]]*\]\([^)]*\)\s*$")


# ----------------------------------------------------------------------------
# 01 Load
# ----------------------------------------------------------------------------

@dataclass
class SourceFile:
    path: Path
    rel_path: str          # e.g. "node-reference/filter.md"
    section: str
    text: str
    sha256: str


def published_files(content_dir: Path = CONTENT_DIR) -> list[SourceFile]:
    """The files the documentation site serves: guide pages listed in
    ``_nav.yaml`` plus every ``node-reference/*.md`` page."""
    nav = yaml.safe_load((content_dir / "_nav.yaml").read_text(encoding="utf-8"))
    paths: dict[str, tuple[Path, str]] = {}
    for section in nav["sections"]:
        for page in section.get("pages", []):
            path = content_dir / section["id"] / f"{page['id']}.md"
            if path.exists():
                paths[path.relative_to(content_dir).as_posix()] = (path, section["id"])
    for path in sorted((content_dir / NODE_SECTION).glob("*.md")):
        paths[path.relative_to(content_dir).as_posix()] = (path, NODE_SECTION)

    files = []
    for rel_path, (path, section) in sorted(paths.items()):
        raw = path.read_bytes()
        files.append(SourceFile(
            path=path,
            rel_path=rel_path,
            section=section,
            text=raw.decode("utf-8"),
            sha256=hashlib.sha256(raw).hexdigest(),
        ))
    return files


def split_front_matter(text: str) -> tuple[dict, str]:
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    return yaml.safe_load(match.group(1)) or {}, text[match.end():]


def page_url(meta: dict, section: str, slug: str) -> str:
    if meta.get("url"):
        return meta["url"]
    return f"/documentation/{section}/{slug}/"


# ----------------------------------------------------------------------------
# 02 Chunk
# ----------------------------------------------------------------------------

@dataclass
class Chunk:
    index: int
    heading: str        # "Filter > Settings"
    anchor: str         # "settings"
    content: str        # Markdown shown to the user
    embed_text: str     # what is sent to the embedding model
    chunk_hash: str = ""


def _sections(body: str, title: str) -> list[tuple[str, str]]:
    """Split a page into ``(h2 heading, markdown)`` pairs, ignoring ``#`` lines
    inside fenced code. Text before the first ``##`` is the page intro."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in body.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not in_fence:
            if _H1.match(line):
                continue  # the title is carried in every chunk's heading
            h2 = _H2.match(line)
            if h2:
                sections.append((h2.group(1).strip(), []))
                continue
        sections[-1][1].append(line)
    return [(heading, "\n".join(lines).strip()) for heading, lines in sections]


def _blocks(markdown_text: str) -> list[str]:
    """Paragraph-level blocks (split on blank lines outside code fences)."""
    blocks, current, in_fence = [], [], False
    for line in markdown_text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_oversized_block(block: str, limit: int) -> list[str]:
    """Split one long block by lines; a table repeats its header row in each part."""
    lines = block.splitlines()
    header: list[str] = []
    if len(lines) > 2 and lines[0].lstrip().startswith("|") and re.match(r"^\s*\|?\s*:?-{3,}", lines[1]):
        header, lines = lines[:2], lines[2:]
    parts, current = [], list(header)
    for line in lines:
        if current != header and len("\n".join(current + [line])) > limit:
            parts.append("\n".join(current))
            current = list(header)
        current.append(line)
    if current != header:
        parts.append("\n".join(current))
    return parts


def _pack(markdown_text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(markdown_text) <= limit:
        return [markdown_text]
    pieces: list[str] = []
    for block in _blocks(markdown_text):
        pieces.extend(_split_oversized_block(block, limit) if len(block) > limit else [block])
    parts, current = [], ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if current and len(candidate) > limit:
            parts.append(current)
            current = piece
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def chunk_document(meta: dict, body: str) -> list[Chunk]:
    title = meta.get("title", "Untitled")
    description = meta.get("description", "")
    context = [f"Page: {title}"]
    if meta.get("doc_type") == "node":
        context.append(f"Ruzivoflow node, category: {meta.get('category', '')}")
    if description:
        context.append(description)

    chunks: list[Chunk] = []
    for heading, markdown_text in _sections(body, title):
        cleaned = "\n".join(l for l in markdown_text.splitlines() if not _IMAGE_LINE.match(l)).strip()
        if not cleaned:
            continue
        full_heading = f"{title} > {heading}" if heading else title
        parts = _pack(cleaned)
        for part_no, part in enumerate(parts, start=1):
            label = full_heading if len(parts) == 1 else f"{full_heading} ({part_no}/{len(parts)})"
            embed_text = "\n".join(context + [f"Section: {label}", "", plain_text(part)])
            chunks.append(Chunk(
                index=len(chunks),
                heading=label,
                anchor=slugify(heading, "-") if heading else "",
                content=part,
                embed_text=embed_text,
            ))

    for chunk in chunks:
        chunk.chunk_hash = hashlib.sha256(f"{PIPELINE_VERSION}\n{chunk.embed_text}".encode("utf-8")).hexdigest()
    return chunks


# ----------------------------------------------------------------------------
# 03 Embed
# ----------------------------------------------------------------------------

_client: genai.Client | None = None


def gemini_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=api_key)
    return _client


def _normalize(vector: list[float]) -> list[float]:
    # Gemini only normalizes the full 3072-dim output; truncated vectors must
    # be normalized for cosine/inner-product search to be meaningful.
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


_RETRY_IN = re.compile(r"retry in ([\d.]+)s", re.I)


def _wait_seconds(exc: Exception, attempt: int) -> float:
    """Use the delay Google suggests on a 429, else exponential backoff."""
    match = _RETRY_IN.search(str(exc))
    if match:
        return float(match.group(1)) + 1
    return min(2 ** attempt * 5, 60)


def embed_texts(texts: list[str], task_type: str, retries: int = 8) -> list[list[float]]:
    """Embed texts in batches. ``task_type`` is RETRIEVAL_DOCUMENT for chunks
    and RETRIEVAL_QUERY for questions."""
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        for attempt in range(retries):
            try:
                response = gemini_client().models.embed_content(model=EMBEDDING_MODEL, contents=batch, config=config)
                break
            except Exception as exc:  # rate limits / transient network errors
                if attempt == retries - 1:
                    raise
                wait = _wait_seconds(exc, attempt)
                reason = "rate limit (429)" if "429" in str(exc) else f"{exc.__class__.__name__}: {str(exc)[:120]}"
                print(f"  embedding batch hit {reason}; retrying in {wait:.0f}s", file=sys.stderr)
                time.sleep(wait)
        vectors.extend(_normalize(list(e.values)) for e in response.embeddings)
    return vectors


# ----------------------------------------------------------------------------
# 04 Store
# ----------------------------------------------------------------------------

def index_file(source: SourceFile) -> tuple[int, int]:
    """(Re)index one file in a single transaction. Returns (chunks, newly embedded)."""
    meta, body = split_front_matter(source.text)
    slug = meta.get("slug") or source.path.stem
    chunks = chunk_document(meta, body)

    # Reuse stored embeddings for unchanged text; only embed the rest.
    hashes = [c.chunk_hash for c in chunks]
    embeddings = dict(RagChunk.objects.filter(chunk_hash__in=hashes).values_list("chunk_hash", "embedding"))
    missing = [c for c in chunks if c.chunk_hash not in embeddings]
    if missing:
        vectors = embed_texts([c.embed_text for c in missing], "RETRIEVAL_DOCUMENT")
        embeddings.update(zip((c.chunk_hash for c in missing), vectors))

    with transaction.atomic():
        document, _ = RagDocument.objects.update_or_create(
            source_path=source.rel_path,
            defaults={
                "url": page_url(meta, source.section, slug),
                "title": meta.get("title", slug),
                "description": meta.get("description", ""),
                "section": source.section,
                "doc_type": meta.get("doc_type", "guide"),
                "category": meta.get("category", ""),
                "content_hash": source.sha256,
                "pipeline_version": PIPELINE_VERSION,
            },
        )
        document.chunks.all().delete()
        RagChunk.objects.bulk_create([
            RagChunk(
                document=document, chunk_index=c.index, heading=c.heading, anchor=c.anchor,
                content=c.content, chunk_hash=c.chunk_hash, embedding=embeddings[c.chunk_hash],
            )
            for c in chunks
        ])
    return len(chunks), len(missing)


def run(full: bool = False, content_dir: Path = CONTENT_DIR) -> dict:
    sources = published_files(content_dir)
    report = {"new": [], "reindexed": [], "unchanged": [], "removed": [], "chunks": 0, "embedded": 0}
    stored = {
        path: (content_hash, version)
        for path, content_hash, version in RagDocument.objects.values_list(
            "source_path", "content_hash", "pipeline_version"
        )
    }

    width = max([len(p) for p in stored] + [len(s.rel_path) for s in sources] + [20]) + 2
    for source in sources:
        previous = stored.get(source.rel_path)
        if previous and not full and previous == (source.sha256, PIPELINE_VERSION):
            report["unchanged"].append(source.rel_path)
            print(f"{source.rel_path:<{width}}Unchanged")
            continue
        status = "New file" if previous is None else "Re-index"
        try:
            n_chunks, n_embedded = index_file(source)
        except Exception:
            print(f"{source.rel_path:<{width}}FAILED", file=sys.stderr)
            raise
        report["new" if previous is None else "reindexed"].append(source.rel_path)
        report["chunks"] += n_chunks
        report["embedded"] += n_embedded
        print(f"{source.rel_path:<{width}}{status}  ({n_chunks} chunks, {n_embedded} embedded)")

    gone = sorted(set(stored) - {s.rel_path for s in sources})
    RagDocument.objects.filter(source_path__in=gone).delete()
    for path in gone:
        print(f"{path:<{width}}Removed")
    report["removed"] = gone

    print(
        f"\n{len(report['new'])} new, {len(report['reindexed'])} re-indexed, "
        f"{len(report['unchanged'])} unchanged, {len(report['removed'])} removed; "
        f"{report['chunks']} chunks written, {report['embedded']} sent to the embedding API."
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index the Ruzivoflow docs into pgvector.")
    parser.add_argument("--full", action="store_true", help="re-index every file, ignoring stored hashes")
    args = parser.parse_args(argv)
    run(full=args.full)


if __name__ == "__main__":
    main()
