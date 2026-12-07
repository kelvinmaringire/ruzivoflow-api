"""
Similarity Search node — find the rows that mean the same thing as a query.

Ask "How can I reset my password?" and get back "Where do I change my
password?" and "I forgot my login password", ranked, even though the wording
barely overlaps. This is the retrieval half of RAG and of document search.

Standalone and offline: spaCy word vectors, no language model, no API key.

How the query gets into the same space as the corpus
----------------------------------------------------
This is the whole problem, and it is why this module imports its embedding
straight from ``text_embedding`` rather than reimplementing it. A similarity
score between two vectors built by two different pieces of code is a number
with no meaning. Reusing that node's own ``embed_with_spacy``, ``resize_matrix``
and ``l2_normalize`` makes "the same settings" a fact rather than a promise.

Two ways to supply the corpus:

- **Raw text** (the default). The node embeds the text column itself, so it
  works directly after Text Loader or Text Cleaner with nothing in between.
- **Precomputed vectors** via ``vector_column``, for the pipeline in the
  design sketch: Text Loader → Text Embedding → Similarity Search. Reuses the
  embedding work already done, which matters once the corpus is large.

The precomputed path has one real trap, and the node refuses rather than
falling into it. Text Embedding's ``tfidf`` provider fits its vector space on
the corpus it was given; the space exists only inside that run, so a brand new
query string cannot be projected into it, and comparing against it would return
confident nonsense. Vectors from that provider are rejected by name, with the
fix stated.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload
# Imported rather than reimplemented on purpose — see the module docstring.
from node_editor.utils.text_ai.text_embedding import (
    DEFAULT_SPACY_MODEL,
    TextEmbeddingError,
    embed_with_spacy,
    l2_normalize,
    resolve_pooling,
    resolve_spacy_model,
)

METRICS = ("cosine", "euclidean", "dot")
DEFAULT_METRIC = "cosine"

DEFAULT_TOP_K = 10
MAX_TOP_K = 1000

DEFAULT_OUTPUT_COLUMN = "similarity"
DEFAULT_RANK_COLUMN = "rank"

#: Providers whose vectors a new query can be compared against. tfidf is
#: excluded because its space is fitted on one corpus and not persisted.
COMPARABLE_PROVIDERS = frozenset({"spacy"})

SAMPLE_TEXT_CHARS = 240


class SimilaritySearchError(ValueError):
    """A configuration this node cannot run. Message is user-facing."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off", ""):
            return False
        return default
    return bool(value)


def resolve_query(form_data: dict) -> str:
    query = str(form_data.get("query") or "").strip()
    if not query:
        raise SimilaritySearchError(
            "Enter a query — the text to find similar rows for."
        )
    return query


def resolve_metric(form_data: dict) -> str:
    metric = str(form_data.get("metric") or DEFAULT_METRIC).strip().lower()
    if metric not in METRICS:
        raise SimilaritySearchError(
            f'Unknown similarity metric "{metric}". Available: {", ".join(METRICS)}.'
        )
    return metric


def resolve_top_k(form_data: dict) -> int:
    """How many rows to return. 0 means every row, still ranked."""
    try:
        top_k = int(form_data.get("top_k", DEFAULT_TOP_K))
    except (TypeError, ValueError):
        return DEFAULT_TOP_K
    return max(0, min(top_k, MAX_TOP_K))


def resolve_min_similarity(form_data: dict) -> Optional[float]:
    raw = form_data.get("min_similarity")
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def text_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_text_column(df: pd.DataFrame, form_data: dict) -> str:
    """Which column holds the documents. Prefers one called "text"."""
    requested = form_data.get("text_column")
    if requested:
        if requested not in df.columns:
            raise SimilaritySearchError(
                f'Column "{requested}" is not in the input data. '
                f'Available: {", ".join(str(c) for c in df.columns)}.'
            )
        return str(requested)

    candidates = text_like_columns(df)
    if not candidates:
        raise SimilaritySearchError("The input data has no text column to search.")
    return "text" if "text" in candidates else candidates[0]


def resolve_vector_column(df: pd.DataFrame, form_data: dict) -> Optional[str]:
    requested = form_data.get("vector_column")
    if not requested:
        return None
    if requested not in df.columns:
        raise SimilaritySearchError(
            f'Vector column "{requested}" is not in the input data. '
            f'Available: {", ".join(str(c) for c in df.columns)}.'
        )
    return str(requested)


def assert_vectors_are_comparable(provider: Optional[str]) -> None:
    """Refuse vectors a new query cannot be projected into.

    Called by the node with the upstream Text Embedding's reported provider.
    Silence here would be the worst outcome available: TF-IDF vectors and a
    spaCy query vector have the same shape and produce perfectly plausible
    similarity scores that mean nothing at all.
    """
    if provider is None or provider in COMPARABLE_PROVIDERS:
        return
    raise SimilaritySearchError(
        f'The vectors in this table were built by Text Embedding\'s "{provider}" '
        f"provider, whose vector space is fitted on the corpus it was given and "
        f"not saved. A new query cannot be placed in that space, so the scores "
        f"would be meaningless. Set that node's provider to spaCy and run it "
        f"again, or clear the vector column here and let this node embed the "
        f"text itself."
    )


# --------------------------------------------------------------------------- #
# Vectors
# --------------------------------------------------------------------------- #

def parse_vector_column(series: pd.Series) -> np.ndarray:
    """Read Text Embedding's JSON vector column back into a matrix."""
    import json

    rows: List[List[float]] = []
    width = 0
    for value in series:
        if isinstance(value, str):
            try:
                vector = json.loads(value)
            except ValueError:
                vector = []
        elif isinstance(value, (list, tuple, np.ndarray)):
            vector = list(value)
        else:
            vector = []
        vector = [float(component) for component in vector]
        width = max(width, len(vector))
        rows.append(vector)

    if not width:
        raise SimilaritySearchError(
            "The vector column holds no usable vectors. Check that the upstream "
            "Text Embedding node has run."
        )
    # A short row means a truncated write rather than a real vector; pad so the
    # matrix is rectangular and let it score near zero.
    return np.array(
        [row + [0.0] * (width - len(row)) for row in rows], dtype=float,
    )


def embed_texts(texts: Sequence[str], form_data: dict) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Embed with Text Embedding's own spaCy path, so the space matches."""
    model_name = resolve_spacy_model(form_data)
    pooling = resolve_pooling(form_data)
    try:
        matrix, meta = embed_with_spacy(list(texts), model_name, pooling)
    except TextEmbeddingError as exc:
        # Same failure, same wording — it is the same loader underneath.
        raise SimilaritySearchError(str(exc)) from exc
    return matrix, meta


def score_against(matrix: np.ndarray, query_vector: np.ndarray, metric: str) -> np.ndarray:
    """Similarity of every row to the query, always higher-is-better.

    Euclidean is a distance, so it is turned into 1 / (1 + d): a perfect match
    scores 1 and it falls away from there. Reporting the raw distance would put
    the best match at the bottom of a column called "similarity".
    """
    if metric == "cosine":
        return l2_normalize(matrix) @ l2_normalize(query_vector.reshape(1, -1))[0]
    if metric == "dot":
        return matrix @ query_vector
    distances = np.linalg.norm(matrix - query_vector.reshape(1, -1), axis=1)
    return 1.0 / (1.0 + distances)


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

def apply_similarity_search(
    df: pd.DataFrame, form_data: dict,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rank the rows by similarity to the query. Returns the frame and stats.

    Pure apart from loading the spaCy pipeline, so a Save Code export runs this
    exact function rather than a paraphrase of it.
    """
    query = resolve_query(form_data)
    metric = resolve_metric(form_data)

    # Checked before the columns are resolved: an empty frame's columns come
    # back as float64 whatever they were meant to hold, so resolving first
    # reports "no text column" for a table whose real problem is that it is
    # empty.
    if len(df) == 0:
        raise SimilaritySearchError(
            "There is nothing to search — the input table is empty."
        )

    text_column = resolve_text_column(df, form_data)
    vector_column = resolve_vector_column(df, form_data)
    top_k = resolve_top_k(form_data)
    min_similarity = resolve_min_similarity(form_data)
    output_column = str(form_data.get("output_column") or DEFAULT_OUTPUT_COLUMN)
    include_rank = _as_bool(form_data.get("include_rank"), True)

    query_matrix, meta = embed_texts([query], form_data)

    query_vector = query_matrix[0]

    if vector_column:
        corpus = parse_vector_column(df[vector_column])
        source = f"column {vector_column}"
        # The stored width has to equal the model's native output, and the
        # query vector is that width by construction.
        #
        # Resizing the query to fit instead would be the subtlest possible way
        # to get this wrong. Text Embedding narrows with Truncated SVD fitted
        # on the whole corpus; the same call on a single query row is
        # degenerate and silently falls back to dropping columns. Two different
        # projections, scores that sort convincingly and mean nothing. So a
        # reduced corpus is refused for the same reason a TF-IDF one is: the
        # space it lives in was fitted on itself and cannot be re-entered.
        if corpus.shape[1] != query_vector.shape[0]:
            raise SimilaritySearchError(
                f"The stored vectors are {corpus.shape[1]}-dimensional but "
                f'"{resolve_spacy_model(form_data)}" embeds this query to '
                f"{query_vector.shape[0]}. If the upstream Text Embedding node "
                f"reduced its dimensions, it did so with a projection fitted on that "
                f"corpus, which a new query cannot be put through — set that node's "
                f"dimensions back to {query_vector.shape[0]}, or clear the vector "
                f"column here and let this node embed the text itself."
            )
    else:
        corpus, _ = embed_texts(list(df[text_column]), form_data)
        source = "embedded here"

    scores = score_against(corpus, query_vector, metric)

    out = df.copy()
    out[output_column] = np.round(scores, 6)
    out = out.sort_values(output_column, ascending=False, kind="mergesort")

    if min_similarity is not None:
        out = out[out[output_column] >= min_similarity]
    if top_k:
        out = out.head(top_k)

    out = out.reset_index(drop=True)
    if include_rank:
        out.insert(0, DEFAULT_RANK_COLUMN, range(1, len(out) + 1))

    returned = out[output_column].tolist()
    stats: Dict[str, Any] = {
        "query": query,
        "metric": metric,
        "text_column": text_column,
        "output_column": output_column,
        "vectors": source,
        "model": meta.get("model", DEFAULT_SPACY_MODEL),
        "dimensions": int(corpus.shape[1]),
        "corpus_rows": int(len(df)),
        "returned_rows": int(len(out)),
        "top_k": top_k,
        "best_similarity": round(float(max(returned)), 6) if returned else None,
        "worst_similarity": round(float(min(returned)), 6) if returned else None,
    }
    if min_similarity is not None:
        stats["min_similarity"] = min_similarity
    # A pipeline with no word vectors falls back to context tensors, which work
    # but retrieve noticeably worse. Worth saying rather than leaving the user
    # to wonder why the ranking is mediocre.
    if meta.get("vector_source"):
        stats["vector_source"] = meta["vector_source"]

    stats["matches"] = [
        {
            "rank": position + 1,
            "text": str(out[text_column].iloc[position])[:SAMPLE_TEXT_CHARS],
            "similarity": float(out[output_column].iloc[position]),
        }
        for position in range(min(len(out), 5))
    ]
    return out, stats


# --------------------------------------------------------------------------- #
# Node plumbing
# --------------------------------------------------------------------------- #

def _empty_init_response(message: str) -> dict:
    return {
        "stats": {"rows": 0, "columns": 0, "column_names": []},
        "message": message,
    }


def _read_parent_frame(node_item: NodeItem) -> pd.DataFrame:
    parent_response = (node_item.parent.response_data or {}) if node_item.parent else {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        raise SimilaritySearchError("No input data. Run the parent node first.")
    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as handle:
        return pd.read_parquet(handle)


def upstream_embedding_provider(node_item: NodeItem) -> Optional[str]:
    """Which provider built the vectors in this node's input, if any.

    Read from the parent's response_data rather than from the frame, because
    provenance is not something a column of numbers can carry.
    """
    parent_response = (node_item.parent.response_data or {}) if node_item.parent else {}
    stats = parent_response.get("embedding_stats")
    if isinstance(stats, dict):
        provider = stats.get("provider")
        return str(provider) if provider else None
    return None


def _node_parquet_response(df: pd.DataFrame, form_data: dict, parquet_doc: Document) -> dict:
    return {
        **table_preview_payload(df, form_data),
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


def vector_like_columns(df: pd.DataFrame) -> List[str]:
    """Columns that look like they hold Text Embedding's JSON vectors."""
    import json

    found: List[str] = []
    for column in df.columns:
        if df[column].dtype != object and not pd.api.types.is_string_dtype(df[column]):
            continue
        for value in df[column].head(5):
            if not isinstance(value, str) or not value.startswith("["):
                continue
            try:
                parsed = json.loads(value)
            except ValueError:
                break
            if isinstance(parsed, list) and len(parsed) > 1 and all(
                isinstance(component, (int, float)) for component in parsed[:5]
            ):
                found.append(column)
            break
    return found


def init_similarity_search_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer
    real column names before a query has been typed."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except SimilaritySearchError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_parquet_response(df, node_item.formData, out_doc)
    response["text_columns_available"] = text_like_columns(df)
    response["vector_columns_available"] = vector_like_columns(df)
    provider = upstream_embedding_provider(node_item)
    if provider:
        response["upstream_embedding_provider"] = provider
    return response


def similarity_search(form_data: dict) -> dict:
    """Dispatcher entry (original_id: similarity_search)."""
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise SimilaritySearchError(
                "No input data. Connect this node to the documents you want to search."
            )

        df = _read_parent_frame(node_item)

        # Provenance lives on the parent node, not in the frame, so the guard
        # belongs here rather than inside the pure function.
        if form_data.get("vector_column"):
            assert_vectors_are_comparable(upstream_embedding_provider(node_item))

        df_out, stats = apply_similarity_search(df, form_data)
        out_doc = persist_node_parquet(node_item, df_out)

        result = _node_parquet_response(df_out, form_data, out_doc)
        result["search_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        result["vector_columns_available"] = vector_like_columns(df)
        return result
    except NodeItem.DoesNotExist:
        raise SimilaritySearchError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise SimilaritySearchError("Parquet document for input data does not exist.")
    except SimilaritySearchError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
