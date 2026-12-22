"""Search the indexed documentation and answer questions WITHOUT an LLM.

The only model call is the Gemini *embedding* of the question (no text
generation). Results come from a hybrid search in PostgreSQL:

* semantic: cosine distance between the question vector and chunk vectors
  (pgvector), which matches meaning ("customers older than 18" -> Filter);
* keyword: Postgres full-text rank on the chunk text (any query word), which
  rewards exact terms such as node names;

merged with reciprocal-rank fusion. The "answer" is extractive: the best
matching documentation section, quoted as written, plus links to related
sections.

    python -m node_editor.ai_assistant.RAG.retrieve "How do I filter customers older than 18?"

``DocsRetriever`` offers the same search as a LangChain retriever, for chains,
tools and LangGraph:

    DocsRetriever(k=3).invoke("How do I filter customers older than 18?")
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import asdict, dataclass

from asgiref.sync import sync_to_async
from django.contrib.postgres.search import SearchQuery, SearchRank
from django.db.models import F
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pgvector.django import CosineDistance
from pydantic import Field

if __name__ == "__main__":  # run with ``python -m``: load Django before its models
    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "ruzivoflow.settings.base")
    django.setup()

from documentation.repository import absolutize

from .database import SEARCH_CONFIG, RagChunk
from .ingest import embed_texts

BASE_URL = os.getenv("RAG_BASE_URL", "http://localhost:8000")
RRF_K = 60                 # reciprocal-rank-fusion constant
CANDIDATES = 40            # rows taken from each search before fusion
MIN_SIMILARITY = 0.55      # below this the best hit is treated as "no answer"

_WORD = re.compile(r"[^\W_]+(?:\.[^\W_]+)*")  # keeps "customers.csv" whole, splits "read_sql"


@dataclass
class Result:
    title: str
    heading: str
    content: str
    url: str            # absolute link to the section
    source_path: str
    doc_type: str
    category: str
    score: float        # fused rank score (for ordering)
    similarity: float   # cosine similarity of question and chunk, 0..1


def _semantic_ids(distance: CosineDistance) -> list[int]:
    """Chunk ids closest in meaning to the question, best first."""
    return list(RagChunk.objects.order_by(distance).values_list("id", flat=True)[:CANDIDATES])


def _keyword_ids(question: str) -> list[int]:
    """Chunk ids sharing any word with the question, best full-text rank first."""
    words = _WORD.findall(question)
    if not words:
        return []
    query = SearchQuery(" or ".join(words), config=SEARCH_CONFIG, search_type="websearch")
    return list(
        RagChunk.objects.filter(tsv=query)
        .order_by(SearchRank(F("tsv"), query, cover_density=True).desc(), "id")
        .values_list("id", flat=True)[:CANDIDATES]
    )


def retrieve(question: str, k: int = 5, *, base_url: str | None = None, retries: int = 8) -> list[Result]:
    """Return the ``k`` most relevant documentation chunks for ``question``.

    ``base_url`` prefixes the links (defaults to ``RAG_BASE_URL``). ``retries``
    is passed to the embedding call: an HTTP endpoint should use 1 so a Gemini
    rate limit fails fast instead of holding the request for a minute.
    """
    question = question.strip()
    if not question:
        return []
    base = (base_url or BASE_URL).rstrip("/")
    vector = embed_texts([question], "RETRIEVAL_QUERY", retries=retries)[0]
    distance = CosineDistance("embedding", vector)

    scores: dict[int, float] = {}
    for ranking in (_semantic_ids(distance), _keyword_ids(question)):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    best_ids = sorted(scores, key=scores.get, reverse=True)[:k]

    chunks = (
        RagChunk.objects.select_related("document")
        .defer("embedding", "tsv")
        .annotate(distance=distance)
        .in_bulk(best_ids)
    )
    results = []
    for chunk_id in best_ids:
        chunk = chunks.get(chunk_id)
        if chunk is None:  # re-indexed between the two queries
            continue
        document = chunk.document
        results.append(Result(
            title=document.title, heading=chunk.heading, content=absolutize(chunk.content, base),
            url=f"{base}{document.url}" + (f"#{chunk.anchor}" if chunk.anchor else ""),
            source_path=document.source_path, doc_type=document.doc_type, category=document.category,
            score=scores[chunk_id], similarity=1 - chunk.distance,
        ))
    return results


def is_match(results: list[Result]) -> bool:
    """True when the best hit is similar enough to count as an answer."""
    return bool(results) and max(r.similarity for r in results) >= MIN_SIMILARITY


def compose_answer(results: list[Result], base_url: str | None = None) -> str:
    """Build the extractive answer from results already retrieved (no API call)."""
    if not is_match(results):
        return ("No matching documentation found for that question.\n"
                f"Browse the docs at {(base_url or BASE_URL).rstrip('/')}/documentation/")

    best = results[0]
    # Add the best page's other strongly matching sections (e.g. "In plain terms"
    # + "Settings"), so the reply covers what and how.
    same_page = [r for r in results[1:] if r.source_path == best.source_path][:1]
    lines = [f"**{best.title}**" + (f" (node, {best.category})" if best.doc_type == "node" else ""), ""]
    for r in [best, *same_page]:
        section = r.heading.split(" > ", 1)[1] if " > " in r.heading else "Overview"
        lines += [f"### {section}", r.content.strip(), ""]
    lines.append(f"Source: {best.url}")

    seen = {best.source_path}
    related = []
    for r in results[1:]:
        if r.source_path not in seen:
            seen.add(r.source_path)
            related.append(f"- {r.heading}: {r.url}")
    if related:
        lines += ["", "See also:", *related[:3]]
    return "\n".join(lines)


def answer(question: str, k: int = 5) -> str:
    """Extractive answer: the best section verbatim plus related links. No LLM."""
    return compose_answer(retrieve(question, k=k))


def to_document(result: Result) -> Document:
    """The chunk text as ``page_content``, every other ``Result`` field as metadata."""
    metadata = asdict(result)
    return Document(page_content=metadata.pop("content"), metadata=metadata)


class DocsRetriever(BaseRetriever):
    """``retrieve`` as a LangChain retriever.

    It always returns the nearest chunks, even for an unrelated question. Check
    ``metadata["similarity"]`` against ``MIN_SIMILARITY`` to tell.
    """

    k: int = Field(default=5, ge=1)
    """Number of chunks to return."""
    base_url: str | None = None
    """Prefix for the links; ``None`` uses ``RAG_BASE_URL``."""
    retries: int = Field(default=8, ge=1)
    """Embedding attempts. Use 1 inside a web request, so a rate limit fails fast."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        results = retrieve(query, k=self.k, base_url=self.base_url, retries=self.retries)
        return [to_document(result) for result in results]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        # LangChain's default uses its own thread pool, where Django never closes
        # the database connections. sync_to_async runs in Django's sync thread.
        return await sync_to_async(self._get_relevant_documents)(query, run_manager=run_manager.get_sync())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ask the Ruzivoflow documentation (no LLM).")
    parser.add_argument("question", nargs="+")
    parser.add_argument("-k", type=int, default=5, help="number of chunks to retrieve")
    parser.add_argument("--hits", action="store_true", help="print the ranked hits instead of an answer")
    args = parser.parse_args(argv)
    question = " ".join(args.question)

    if args.hits:
        for i, r in enumerate(retrieve(question, k=args.k), start=1):
            print(f"{i}. [{r.similarity:.3f} sim | {r.score:.4f} rrf] {r.heading}  ({r.source_path})")
        return
    print(answer(question, k=args.k))


if __name__ == "__main__":
    main()
