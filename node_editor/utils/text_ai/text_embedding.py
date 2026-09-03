"""
Text Embedding node — turn text into vectors you can compare.

Two providers, and the difference between them is the whole point of the node:

``spacy``   Semantic embeddings from a spaCy pipeline installed on this server.
            A row's vector is the average of its words' vectors, and those word
            vectors were trained on which words keep company with which — so
            similarity here is about meaning, not about shared spelling. Local,
            free, offline, deterministic: no API key, no per-run cost, no
            network, no text leaving the machine. It does need the model
            package installed (``python -m spacy download en_core_web_md``);
            the node says so by name when it is not.

``tfidf``   Local, free, offline, scikit-learn. This is a LEXICAL model: it
            scores which words a row contains, so two paraphrases with no
            shared words are near-orthogonal. Setting ``dimensions`` runs
            Truncated SVD over it (classic LSA), which recovers a little
            co-occurrence-based similarity — but only a little, and only
            between words that appear together somewhere in your own corpus.

What ``spacy`` is NOT is a sentence model, and the honest numbers matter more
than the label. Measured on this repo's own semantic_pairs fixture — eight
four-word paraphrases sharing no content words — it puts 1 of 8 rows next to
its twin, where TF-IDF manages 2. On twenty-word paraphrases it gets 8 of 16
where TF-IDF gets 6. Averaging a handful of word vectors throws away word order
and composition, and en_core_web_md's table is pruned to 20k rows so that
distinct words ("cat" and "dog") can end up sharing one vector. The longer the
text, the better the average behaves.

So the provider choice is a real choice, not a free upgrade, and it is stated
on the panel and in the docs rather than buried — a vector that measures the
wrong thing produces a workflow that runs perfectly and answers the wrong
question, whichever direction the mistake goes in.

Sentence Transformers is the obvious third provider and the one that would
actually close this gap; it needs torch in the image, which this deployment
does not carry today.

Nothing here calls a hosted model. The node ran on Gemini's embedding API
first, and moving it onto spaCy is what makes it standalone: no key to
provision, no spend to explain, no vendor able to change the numbers under a
saved workflow.

Output is either one JSON ``embedding`` column or one numeric column per
dimension — the latter is what Clustering and Train want, since they need
numbers rather than a blob.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

PROVIDERS = ("spacy", "tfidf")
DEFAULT_PROVIDER = "spacy"

#: The pipelines offered in the panel. Any other installed model name is
#: accepted too (a server with de_core_news_md should be able to use it) —
#: this list is what the UI suggests, not a whitelist.
SPACY_MODELS = ("en_core_web_md", "en_core_web_lg", "en_core_web_sm")

#: Overridable so a deployment that ships a different pipeline can make it the
#: default without every saved node having to name it.
DEFAULT_SPACY_MODEL = os.getenv("SPACY_EMBEDDING_MODEL", "en_core_web_md")

#: spaCy's own naming convention: language code, then the pipeline name.
#: Rejecting anything else early turns a typo into a clear message instead of
#: an OSError from deep inside spacy.load.
_MODEL_NAME = re.compile(r"^[a-z]{2,3}_[a-z0-9_]+$")

#: How the token vectors become one row vector.
#:
#: ``mean``    spaCy's own ``Doc.vector`` — the average of every token.
#: ``content`` the average over content words only, dropping stopwords,
#:             punctuation and whitespace. On short rows this is the better
#:             default by a clear margin: "The battery dies within hours" is
#:             half function words, and averaging those in pulls every row
#:             toward the same bland centre.
POOLINGS = ("content", "mean")
DEFAULT_POOLING = "content"

#: Only the component that produces contextual vectors is worth running. The
#: parser, tagger and NER cost time and change nothing about the vectors, and
#: the small pipelines have no static vectors at all — for those, tok2vec is
#: what makes ``Token.vector`` return anything but zeros.
_KEEP_PIPES = frozenset({"tok2vec"})

#: 300 is the native width of the default model, so the default setting asks
#: for exactly what the model produces and no reduction runs.
DEFAULT_DIMENSIONS = 300
MIN_DIMENSIONS = 8
MAX_DIMENSIONS = 3072

OUTPUT_MODES = ("vector", "columns")
DEFAULT_OUTPUT_MODE = "vector"
DEFAULT_OUTPUT_COLUMN = "embedding"

#: Rows per ``nlp.pipe`` batch. Bigger batches are faster and hold more docs in
#: memory at once; this is spaCy's own default order of magnitude.
EMBED_BATCH_SIZE = 100

#: Longer than this and the row is truncated before it reaches spaCy, which
#: raises above its own ``max_length`` rather than degrading. A row this long
#: is a document that belongs in a Text Loader split, not one table cell.
MAX_TEXT_CHARS = 100_000

#: Refuse to spread more than this many dimensions across real columns. 3072
#: columns is not a table anyone can use, and pandas/parquet handle it badly.
MAX_DIMENSION_COLUMNS = 512

#: Rows considered when looking for the most similar pairs shown in the panel.
#: The search is O(n^2); this keeps a demonstration from becoming the slowest
#: part of the node on a large table.
SIMILAR_PAIR_ROW_LIMIT = 200
SIMILAR_PAIR_COUNT = 5
SIMILAR_PAIR_TEXT_CHARS = 120


class TextEmbeddingError(ValueError):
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


def resolve_provider(form_data: dict) -> str:
    provider = str(form_data.get("provider") or DEFAULT_PROVIDER).strip().lower()
    if provider not in PROVIDERS:
        raise TextEmbeddingError(
            f'Unknown embedding provider "{provider}". Available: {", ".join(PROVIDERS)}.'
        )
    return provider


def resolve_spacy_model(form_data: dict) -> str:
    """Which pipeline to load. Any spaCy-shaped name is allowed, not just the
    three the panel offers — whether it is actually installed is decided by
    ``load_spacy_model``, which can say so by name."""
    model = str(form_data.get("spacy_model") or DEFAULT_SPACY_MODEL).strip().lower()
    if not _MODEL_NAME.match(model):
        raise TextEmbeddingError(
            f'"{model}" is not a spaCy model name. Expected something like '
            f'{", ".join(SPACY_MODELS)}.'
        )
    return model


def resolve_pooling(form_data: dict) -> str:
    pooling = str(form_data.get("pooling") or DEFAULT_POOLING).strip().lower()
    if pooling not in POOLINGS:
        raise TextEmbeddingError(
            f'Unknown pooling "{pooling}". Available: {", ".join(POOLINGS)}.'
        )
    return pooling


def resolve_dimensions(form_data: dict) -> int:
    try:
        dimensions = int(form_data.get("dimensions", DEFAULT_DIMENSIONS))
    except (TypeError, ValueError):
        return DEFAULT_DIMENSIONS
    return max(MIN_DIMENSIONS, min(dimensions, MAX_DIMENSIONS))


def text_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_text_column(df: pd.DataFrame, form_data: dict) -> str:
    """Which column to embed. Prefers one called "text", as Text Loader makes."""
    requested = form_data.get("text_column")
    if requested:
        if requested not in df.columns:
            raise TextEmbeddingError(
                f'Column "{requested}" is not in the input data. '
                f'Available: {", ".join(str(c) for c in df.columns)}.'
            )
        return str(requested)

    candidates = text_like_columns(df)
    if not candidates:
        raise TextEmbeddingError("The input data has no text column to embed.")
    return "text" if "text" in candidates else candidates[0]


def resolve_output_mode(form_data: dict) -> str:
    mode = str(form_data.get("output_mode") or DEFAULT_OUTPUT_MODE).strip().lower()
    return mode if mode in OUTPUT_MODES else DEFAULT_OUTPUT_MODE


# --------------------------------------------------------------------------- #
# Vector maths
# --------------------------------------------------------------------------- #

def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, so cosine similarity is a plain dot product.

    Also what makes a reduced vector comparable again: SVD output is not unit
    length, so skipping this quietly scales every similarity wrong. A zero row
    (empty text) is left alone rather than turned into NaN.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def resize_matrix(matrix: np.ndarray, dimensions: int) -> np.ndarray:
    """Make the matrix exactly ``dimensions`` wide.

    Narrowing goes through Truncated SVD rather than dropping columns: the
    dimensions of a word-vector space are not individually meaningful, so
    keeping the first N of them throws away real information for no reason,
    while SVD keeps the directions the corpus actually varies along. SVD needs
    strictly fewer components than both rows and features, so a corpus too
    small for the requested width is padded back out — a downstream node that
    expects a fixed width gets one either way.
    """
    rows, width = matrix.shape
    if width == dimensions:
        return matrix

    if dimensions < width:
        usable = min(dimensions, rows - 1, width - 1)
        if usable >= 2:
            from sklearn.decomposition import TruncatedSVD

            reduced = TruncatedSVD(n_components=usable, random_state=0).fit_transform(matrix)
        else:
            reduced = matrix[:, :dimensions]
    else:
        reduced = matrix

    out = np.zeros((rows, dimensions), dtype=float)
    keep = min(dimensions, reduced.shape[1])
    out[:, :keep] = reduced[:, :keep]
    return out


def most_similar_pairs(
    matrix: np.ndarray, texts: Sequence[str], *, count: int = SIMILAR_PAIR_COUNT,
) -> List[dict]:
    """The closest row pairs, for the panel to show that the vectors mean something.

    Rows are already unit length, so the cosine similarity of every pair is one
    matrix multiply. The diagonal and the lower triangle are masked out: a row
    is trivially identical to itself, and each pair should appear once.
    """
    rows = min(len(matrix), SIMILAR_PAIR_ROW_LIMIT)
    if rows < 2:
        return []

    window = matrix[:rows]
    similarity = window @ window.T
    similarity[np.tril_indices(rows)] = -np.inf

    pairs: List[dict] = []
    flat = similarity.ravel()
    take = min(count, int(np.isfinite(flat).sum()))
    if take <= 0:
        return []

    for flat_index in np.argsort(flat)[::-1][:take]:
        left, right = divmod(int(flat_index), rows)
        score = float(similarity[left, right])
        if not math.isfinite(score):
            continue
        pairs.append({
            "row_a": left,
            "row_b": right,
            "similarity": round(score, 4),
            "text_a": str(texts[left])[:SIMILAR_PAIR_TEXT_CHARS],
            "text_b": str(texts[right])[:SIMILAR_PAIR_TEXT_CHARS],
        })
    return pairs


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #

def embed_with_tfidf(texts: Sequence[str], dimensions: int) -> np.ndarray:
    """Local TF-IDF, reduced to ``dimensions`` with Truncated SVD (LSA).

    Lexical, not semantic — see the module docstring. SVD needs strictly fewer
    components than features, so the width is clamped to what the corpus can
    actually support and ``resize_matrix`` pads the result back out; a
    downstream node that expects a fixed width gets one either way.

    The SVD runs on the sparse matrix rather than a densified copy: a table of
    any size has a vocabulary in the tens of thousands, and materialising
    rows x vocabulary as float64 is how a node that worked on a sample runs the
    server out of memory on the real thing.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    cleaned = [text if isinstance(text, str) else "" for text in texts]
    vectorizer = TfidfVectorizer(lowercase=True, strip_accents="unicode")
    try:
        counts = vectorizer.fit_transform(cleaned)
    except ValueError:
        # Raised when every row is empty or entirely stopwords — no vocabulary
        # at all. An all-zero matrix is the honest answer; failing the node
        # over a column of blanks is not.
        return np.zeros((len(cleaned), dimensions), dtype=float)

    usable = max(1, min(dimensions, counts.shape[1] - 1, counts.shape[0] - 1))
    if usable < 2:
        # A corpus too small to decompose at all — one row, or a two-word
        # vocabulary. Densifying is safe precisely because it is that small.
        return resize_matrix(counts.toarray(), dimensions)

    reduced = TruncatedSVD(n_components=usable, random_state=0).fit_transform(counts)
    return resize_matrix(reduced, dimensions)


#: Loaded pipelines, keyed by model name. spacy.load re-reads several hundred
#: megabytes from disk and rebuilds the vocabulary each time; a node run
#: embedding one table would otherwise pay that on every call, and a workflow
#: with two embedding nodes would pay it twice.
_MODEL_CACHE: Dict[str, Any] = {}


def load_spacy_model(model_name: str):
    """Load (and cache) a spaCy pipeline, or explain how to install it.

    The missing-model case is the one worth handling carefully: it is the only
    way this node fails on a correctly configured workflow, it is an
    administrator's job to fix rather than the user's, and spaCy's own OSError
    for it is four paragraphs of installation prose.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        import spacy
    except ImportError as exc:  # pragma: no cover - depends on the deployment
        raise TextEmbeddingError(
            "The 'spacy' package is not installed on this server, so semantic "
            "embeddings are unavailable. Switch the provider to TF-IDF for local "
            "lexical vectors, or ask an administrator to install spaCy."
        ) from exc

    try:
        nlp = spacy.load(model_name)
    except (OSError, IOError) as exc:
        raise TextEmbeddingError(
            f'The spaCy model "{model_name}" is not installed on this server. An '
            f"administrator can install it with: python -m spacy download {model_name}. "
            f"Until then, switch the provider to TF-IDF for local lexical vectors."
        ) from exc

    _MODEL_CACHE[model_name] = nlp
    return nlp


def _pool_document(doc, pooling: str) -> np.ndarray:
    """One row vector from one spaCy Doc.

    ``content`` falls back to the whole-document average whenever dropping the
    function words would leave nothing — a row like "it is what it is" still
    has to produce a vector, and an all-zero one would make it look identical
    to a blank row.
    """
    if pooling == "mean" or not len(doc):
        return np.asarray(doc.vector, dtype=float)

    tokens = [
        token for token in doc
        if not (token.is_stop or token.is_punct or token.is_space)
    ]
    if not tokens:
        return np.asarray(doc.vector, dtype=float)
    return np.asarray(np.mean([token.vector for token in tokens], axis=0), dtype=float)


def embed_with_spacy(
    texts: Sequence[str], model_name: str, pooling: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Semantic embeddings from a local spaCy pipeline.

    Returns the matrix at the model's native width plus what it was: the panel
    and the docs both make claims about *which* model produced a number, and a
    workflow re-run against a differently configured server should be able to
    show that it changed.
    """
    nlp = load_spacy_model(model_name)
    disable = [name for name in nlp.pipe_names if name not in _KEEP_PIPES]

    cleaned = [
        (text if isinstance(text, str) else "")[:MAX_TEXT_CHARS] for text in texts
    ]

    vectors: List[np.ndarray] = []
    for doc in nlp.pipe(cleaned, batch_size=EMBED_BATCH_SIZE, disable=disable):
        vectors.append(_pool_document(doc, pooling))

    # Width is measured rather than assumed. A pipeline with static vectors
    # reports it up front, but a small pipeline has none and its width comes
    # from tok2vec — where an EMPTY doc returns a zero-length vector while a
    # real one returns 96 floats. Taking the widest row and zero-filling the
    # rest is what keeps those two in the same matrix.
    width = max((vector.shape[0] for vector in vectors), default=0)
    if not width:
        width = int(getattr(nlp.vocab, "vectors_length", 0)) or 1

    matrix = np.zeros((len(cleaned), width), dtype=float)
    for index, vector in enumerate(vectors):
        if vector.shape[0] == width:
            matrix[index] = vector

    has_static_vectors = bool(getattr(nlp.vocab, "vectors", None) is not None
                              and nlp.vocab.vectors.shape[0])
    info = {
        "model_name": model_name,
        "native_dimensions": width,
        "pooling": pooling,
        # Static word vectors are the trained-on-a-corpus kind. A pipeline
        # without them still produces vectors — tok2vec's contextual tensors —
        # which are real but noticeably weaker, so the difference is reported
        # rather than smoothed over.
        "vector_source": "static" if has_static_vectors else "contextual",
    }
    return matrix, info


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

def _attach_vectors(
    df: pd.DataFrame, matrix: np.ndarray, output_mode: str, output_column: str,
) -> pd.DataFrame:
    """Write the vectors onto the frame in the requested shape."""
    out = df.copy()

    if output_mode == "columns":
        width = matrix.shape[1]
        if width > MAX_DIMENSION_COLUMNS:
            raise TextEmbeddingError(
                f"{width} dimensions is too many to spread across columns "
                f"(limit {MAX_DIMENSION_COLUMNS}). Lower the dimensions, or keep the "
                f"output as a single vector column."
            )
        for index in range(width):
            out[f"{output_column}_{index}"] = matrix[:, index]
        return out

    # Stored as JSON text, not as a list: the parquet layer rewrites list
    # columns to JSON anyway, so writing it here keeps what the preview shows
    # and what the next node reads identical.
    out[output_column] = [
        json.dumps([round(float(value), 6) for value in row]) for row in matrix
    ]
    return out


def apply_text_embedding(
    df: pd.DataFrame, form_data: dict,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Embed the chosen column. Returns the frame and its stats.

    Pure, local and deterministic — no network, no key, no clock — so a Save
    Code export runs this exact function and gets this exact answer rather than
    a paraphrase of it.
    """
    provider = resolve_provider(form_data)
    column = resolve_text_column(df, form_data)
    requested_dimensions = resolve_dimensions(form_data)
    output_mode = resolve_output_mode(form_data)
    output_column = str(form_data.get("output_column") or DEFAULT_OUTPUT_COLUMN)
    normalize = _as_bool(form_data.get("normalize"), True)

    texts = [value if isinstance(value, str) else "" for value in df[column]]

    stats: Dict[str, Any] = {
        "provider": provider,
        "semantic": provider == "spacy",
        "text_column": column,
        "requested_dimensions": requested_dimensions,
        "output_mode": output_mode,
        "normalized": normalize,
        "rows_embedded": int(len(df)),
        "empty_rows": int(sum(1 for text in texts if not text.strip())),
    }

    if provider == "spacy":
        model_name = resolve_spacy_model(form_data)
        pooling = resolve_pooling(form_data)
        matrix, info = embed_with_spacy(texts, model_name, pooling)
        # Asking for more dimensions than the model has would zero-pad, which
        # buys columns and no information. The native width is the ceiling, and
        # requested_dimensions above records what was asked for.
        dimensions = min(requested_dimensions, info["native_dimensions"])
        matrix = resize_matrix(matrix, dimensions)
        stats["model"] = info["model_name"]
        stats["native_dimensions"] = info["native_dimensions"]
        stats["pooling"] = info["pooling"]
        stats["vector_source"] = info["vector_source"]
        stats["reduced"] = dimensions < info["native_dimensions"]
    else:
        matrix = embed_with_tfidf(texts, requested_dimensions)
        stats["model"] = "tfidf+svd"

    if matrix.size == 0:
        matrix = np.zeros((len(df), requested_dimensions), dtype=float)
    if normalize:
        matrix = l2_normalize(matrix)

    out = _attach_vectors(df, matrix, output_mode, output_column)

    stats["dimensions"] = int(matrix.shape[1])
    stats["similar_pairs"] = most_similar_pairs(
        matrix if normalize else l2_normalize(matrix), texts,
    )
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
        raise TextEmbeddingError("No input data. Run the parent node first.")
    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as handle:
        return pd.read_parquet(handle)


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


def init_text_embedding_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer real
    column names before anything is configured.

    Deliberately does NOT embed anything. Every other transform node previews
    its work on connection, but this one would load a several-hundred-megabyte
    pipeline and walk the whole table to do it, before the user has chosen a
    provider or a column.
    """
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except TextEmbeddingError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_parquet_response(df, node_item.formData, out_doc)
    response["text_columns_available"] = text_like_columns(df)
    return response


def text_embedding(form_data: dict) -> dict:
    """Dispatcher entry (original_id: text_embedding).

    Embedding is opt-in through ``execute_embedding``: every panel save runs
    the handler, and embedding a large table means loading a pipeline and
    walking every row, so a keystroke-driven save would spend minutes of server
    time per edit. The workflow runner sets the flag, and so does the panel's
    Embed button.
    """
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise TextEmbeddingError(
                "No input data. Connect this node to a text source first."
            )

        df = _read_parent_frame(node_item)

        if not _as_bool(form_data.get("execute_embedding")):
            # Config-only save: keep whatever the last real run produced rather
            # than blanking the panel.
            return {
                "preserve_previous_output": True,
                "text_columns_available": text_like_columns(df),
                "message": "Configuration saved. Press Embed to generate vectors.",
            }

        df_out, stats = apply_text_embedding(df, form_data)
        out_doc = persist_node_parquet(node_item, df_out)

        result = _node_parquet_response(df_out, form_data, out_doc)
        result["embedding_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        return result
    except NodeItem.DoesNotExist:
        raise TextEmbeddingError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise TextEmbeddingError("Parquet document for input data does not exist.")
    except TextEmbeddingError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
