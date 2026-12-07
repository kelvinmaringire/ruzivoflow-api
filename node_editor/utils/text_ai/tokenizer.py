"""
Tokenizer node — break text into words, sentences, subwords or characters.

Three of the four modes are rules, and the fourth is worth explaining.

``subword`` runs real byte-pair encoding, trained on the text of the column it
is pointed at. It is NOT GPT's or BERT's vocabulary: those ship with a
pretrained merge table, and reproducing one needs the model's own tokenizer
file, which this app does not carry and cannot invent. What this node gives you
instead is a BPE learned from your own corpus — the same algorithm, the same
kind of output (``tokenizing`` -> ``token`` + ``##izing``), segmented around the
words your data actually contains rather than a general-purpose crawl.

That distinction matters and is stated in the node's documentation too: use this
for features, vocabulary analysis and OOV-rate work, and use the model's own
tokenizer when the tokens have to line up with a specific transformer.

Everything is stdlib and pandas. No NLP package, no model download, and a Save
Code export that runs with nothing but pandas installed.

Output is either a ``tokens`` column of JSON text alongside a ``token_count``,
or one row per token — the long shape that feeds straight into Aggregation for
word frequencies.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

MODES = ("word", "sentence", "subword", "character")
DEFAULT_MODE = "word"

OUTPUT_MODES = ("column", "rows")
DEFAULT_OUTPUT_MODE = "column"
#: Plural for the column of token lists, singular for one-row-per-token — the
#: name should read correctly against what a row of that table actually holds.
DEFAULT_OUTPUT_COLUMN = "tokens"
DEFAULT_ROW_TOKEN_COLUMN = "token"

#: BPE merge operations learned by default. A few hundred is enough to split
#: the common affixes out of an ordinary corpus; far more starts memorising
#: whole words, which is the opposite of what subword tokenizing is for.
DEFAULT_NUM_MERGES = 300
MIN_NUM_MERGES = 10
MAX_NUM_MERGES = 5000

#: Cap on the words BPE trains from. Training is quadratic-ish in the number of
#: distinct symbols, and a merge table learned from the first 50k words of a
#: column is indistinguishable in practice from one learned from a million.
MAX_TRAINING_WORDS = 50000

#: How many of the most frequent tokens the panel gets back.
TOP_TOKEN_COUNT = 15

#: Marks a word's end during BPE, so "in" at the end of a word and "in" at the
#: start are learned as different symbols. Stripped before the tokens are shown.
_END_OF_WORD = "</w>"

_WORD = re.compile(r"\w+(?:['‘’]\w+)*", re.UNICODE)
_WORD_OR_PUNCT = re.compile(r"\w+(?:['‘’]\w+)*|[^\w\s]", re.UNICODE)

#: Split at the whitespace that follows terminal punctuation. Two alternatives
#: because Python's lookbehind is fixed-width and the punctuation may be
#: followed by a closing quote or bracket: `She said "stop." Then...`. Matching
#: the closer as part of the separator instead would delete it — re.split drops
#: what it matches, and the sentence would come back missing its quote.
_SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?…])\s+|(?<=[.!?…]["\'’”)\]])\s+')

#: Words that end in a full stop without ending the sentence.
_ABBREVIATIONS = frozenset("""
mr mrs ms dr prof sr jr st rev hon capt sgt lt col gen
vs etc al fig figs no nos vol vols pp ed eds inc ltd co corp dept univ
jan feb mar apr jun jul aug sept sep oct nov dec
approx est max min ref
""".split())


class TokenizerError(ValueError):
    """A configuration this node cannot run. Message is user-facing."""


# --------------------------------------------------------------------------- #
# Word, sentence and character modes
# --------------------------------------------------------------------------- #

def tokenize_words(text: str, *, include_punctuation: bool = False) -> List[str]:
    """Words, with internal apostrophes kept so "don't" stays one token."""
    pattern = _WORD_OR_PUNCT if include_punctuation else _WORD
    return pattern.findall(text)


def _ends_with_abbreviation(sentence: str) -> bool:
    """True when a full stop is part of the last word rather than the end of it.

    Covers the two cases that actually break naive splitting: a known
    abbreviation ("Dr."), and an initial ("J. R. Tolkien"), where a single
    letter before the stop is never a sentence ending.
    """
    if not sentence.endswith("."):
        return False
    last = sentence[:-1].split()[-1] if sentence[:-1].split() else ""
    stripped = last.strip("([\"'").lower()
    if stripped in _ABBREVIATIONS:
        return True
    return len(stripped) == 1 and stripped.isalpha()


def tokenize_sentences(text: str) -> List[str]:
    """Sentences, re-joining fragments split at an abbreviation or an initial."""
    text = text.strip()
    if not text:
        return []

    sentences: List[str] = []
    for part in _SENTENCE_BOUNDARY.split(text):
        part = part.strip()
        if not part:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def tokenize_characters(text: str, *, include_whitespace: bool = False) -> List[str]:
    """Every character its own token; whitespace dropped unless asked for."""
    if include_whitespace:
        return list(text)
    return [char for char in text if not char.isspace()]


# --------------------------------------------------------------------------- #
# Subword mode: byte-pair encoding, trained on the column itself
# --------------------------------------------------------------------------- #

def _merge_pair(symbols: Tuple[str, ...], pair: Tuple[str, str]) -> Tuple[str, ...]:
    """Replace every occurrence of ``pair`` in ``symbols`` with the joined symbol."""
    first, second = pair
    merged: List[str] = []
    index = 0
    while index < len(symbols):
        if (
            index < len(symbols) - 1
            and symbols[index] == first
            and symbols[index + 1] == second
        ):
            merged.append(first + second)
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return tuple(merged)


def learn_bpe(word_counts: Counter, num_merges: int) -> List[Tuple[str, str]]:
    """Learn a BPE merge table from a word -> frequency mapping.

    Ties are broken on the pair itself rather than on dict order, so the same
    corpus always produces the same merge table — a tokenizer that segmented
    differently between two runs of the same workflow would be worse than
    useless downstream.
    """
    vocabulary: Dict[Tuple[str, ...], int] = {
        tuple(word) + (_END_OF_WORD,): count for word, count in word_counts.items()
    }
    merges: List[Tuple[str, str]] = []

    for _ in range(num_merges):
        pairs: Counter = Counter()
        for symbols, count in vocabulary.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += count
        if not pairs:
            break
        best_pair, best_count = min(
            pairs.items(), key=lambda item: (-item[1], item[0]),
        )
        # A pair seen once is a spelling, not a pattern.
        if best_count < 2:
            break
        merges.append(best_pair)
        vocabulary = {
            _merge_pair(symbols, best_pair): count
            for symbols, count in vocabulary.items()
        }

    return merges


def apply_bpe(word: str, merge_ranks: Dict[Tuple[str, str], int]) -> List[str]:
    """Segment one word with a learned merge table, highest-priority merge first."""
    if not word:
        return []
    symbols: Tuple[str, ...] = tuple(word) + (_END_OF_WORD,)

    while len(symbols) > 1:
        candidates = [
            (merge_ranks[pair], pair)
            for pair in zip(symbols, symbols[1:])
            if pair in merge_ranks
        ]
        if not candidates:
            break
        symbols = _merge_pair(symbols, min(candidates)[1])

    pieces = [symbol.replace(_END_OF_WORD, "") for symbol in symbols]
    pieces = [piece for piece in pieces if piece]
    # WordPiece-style continuation marks, so a reader can see where a word was
    # cut: "tokenizing" -> ["token", "##izing"].
    return [pieces[0]] + [f"##{piece}" for piece in pieces[1:]]


def train_subword_model(texts, num_merges: int) -> Dict[Tuple[str, str], int]:
    """Build the merge-rank table this column's subword tokenizing will use."""
    word_counts: Counter = Counter()
    total = 0
    for text in texts:
        if not isinstance(text, str):
            continue
        for word in _WORD.findall(text.lower()):
            word_counts[word] += 1
            total += 1
            if total >= MAX_TRAINING_WORDS:
                break
        if total >= MAX_TRAINING_WORDS:
            break

    merges = learn_bpe(word_counts, num_merges)
    return {pair: rank for rank, pair in enumerate(merges)}


def tokenize_subwords(text: str, merge_ranks: Dict[Tuple[str, str], int]) -> List[str]:
    tokens: List[str] = []
    for word in _WORD.findall(text.lower()):
        tokens.extend(apply_bpe(word, merge_ranks))
    return tokens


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


def resolve_mode(form_data: dict) -> str:
    mode = str(form_data.get("mode") or DEFAULT_MODE).strip().lower()
    if mode not in MODES:
        raise TokenizerError(
            f'Unknown tokenization mode "{mode}". Available: {", ".join(MODES)}.'
        )
    return mode


def resolve_output_mode(form_data: dict) -> str:
    mode = str(form_data.get("output_mode") or DEFAULT_OUTPUT_MODE).strip().lower()
    return mode if mode in OUTPUT_MODES else DEFAULT_OUTPUT_MODE


def resolve_num_merges(form_data: dict) -> int:
    try:
        merges = int(form_data.get("num_merges", DEFAULT_NUM_MERGES))
    except (TypeError, ValueError):
        return DEFAULT_NUM_MERGES
    return max(MIN_NUM_MERGES, min(merges, MAX_NUM_MERGES))


def text_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_text_column(df: pd.DataFrame, form_data: dict) -> str:
    """Which column to tokenize.

    With no choice, prefer a column actually called "text" — that is what Text
    Loader produces and this node most often follows one — then fall back to
    the first text column there is.
    """
    requested = form_data.get("text_column")
    if requested:
        if requested not in df.columns:
            raise TokenizerError(
                f'Column "{requested}" is not in the input data. '
                f'Available: {", ".join(str(c) for c in df.columns)}.'
            )
        return str(requested)

    candidates = text_like_columns(df)
    if not candidates:
        raise TokenizerError("The input data has no text column to tokenize.")
    return "text" if "text" in candidates else candidates[0]


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

def build_tokenizer(df: pd.DataFrame, column: str, form_data: dict):
    """Return a one-argument callable that tokenizes a single string.

    Subword mode trains its merge table once, here, rather than per row — the
    table describes the whole column and re-learning it for every row would
    both be slow and give each row a different segmentation.
    """
    mode = resolve_mode(form_data)

    if mode == "word":
        include_punctuation = _as_bool(form_data.get("include_punctuation"))
        return lambda text: tokenize_words(text, include_punctuation=include_punctuation)
    if mode == "sentence":
        return tokenize_sentences
    if mode == "character":
        include_whitespace = _as_bool(form_data.get("include_whitespace"))
        return lambda text: tokenize_characters(text, include_whitespace=include_whitespace)

    merge_ranks = train_subword_model(df[column], resolve_num_merges(form_data))
    return lambda text: tokenize_subwords(text, merge_ranks)


def apply_tokenizer(
    df: pd.DataFrame, form_data: dict, *, tokenize=None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Tokenize the chosen column. Returns the frame and its stats.

    Pure: no Document or NodeItem involved, so a Save Code export runs this
    exact function rather than a paraphrase of it.

    ``tokenize`` lets a caller hand in an already-built tokenizer. The node
    passes one so subword mode trains its merge table once per run instead of
    once here and again for the panel's sample.
    """
    mode = resolve_mode(form_data)
    column = resolve_text_column(df, form_data)
    output_mode = resolve_output_mode(form_data)

    explicit_column = form_data.get("output_column")
    if output_mode == "rows":
        output_column = str(explicit_column or DEFAULT_ROW_TOKEN_COLUMN)
    else:
        output_column = str(explicit_column or DEFAULT_OUTPUT_COLUMN)

    if tokenize is None:
        tokenize = build_tokenizer(df, column, form_data)

    token_lists: List[List[str]] = [
        tokenize(value) if isinstance(value, str) else []
        for value in df[column]
    ]

    counts = Counter(token for tokens in token_lists for token in tokens)
    total_tokens = sum(len(tokens) for tokens in token_lists)

    stats: Dict[str, Any] = {
        "mode": mode,
        "text_column": column,
        "output_mode": output_mode,
        "total_tokens": total_tokens,
        "unique_tokens": len(counts),
        "rows_in": int(len(df)),
        "mean_tokens_per_row": round(total_tokens / len(df), 2) if len(df) else 0,
        "top_tokens": [
            {"token": token, "count": count}
            for token, count in counts.most_common(TOP_TOKEN_COUNT)
        ],
    }
    if mode == "subword":
        stats["num_merges"] = resolve_num_merges(form_data)

    if output_mode == "rows":
        out = _explode_to_rows(df, token_lists, output_column)
    else:
        out = df.copy()
        # Stored as JSON text, not as a list: the parquet layer rewrites list
        # columns to JSON anyway, so writing it here keeps what the preview
        # shows and what the next node reads identical.
        out[output_column] = [json.dumps(tokens, ensure_ascii=False) for tokens in token_lists]
        out[f"{output_column}_count"] = [len(tokens) for tokens in token_lists]

    stats["rows_out"] = int(len(out))
    return out, stats


def _explode_to_rows(
    df: pd.DataFrame, token_lists: List[List[str]], output_column: str,
) -> pd.DataFrame:
    """One row per token, every other column carried along.

    Rows that produced no tokens drop out — an empty cell has nothing to say in
    a long-format table, and keeping it as a null token would corrupt any count
    taken downstream.
    """
    positions: List[int] = []
    tokens: List[str] = []
    indices: List[int] = []
    for row_position, row_tokens in enumerate(token_lists):
        for token_index, token in enumerate(row_tokens):
            positions.append(row_position)
            tokens.append(token)
            indices.append(token_index)

    out = df.iloc[positions].reset_index(drop=True)
    out[output_column] = tokens
    out["token_index"] = indices
    return out


def build_sample(df: pd.DataFrame, column: str, tokenize) -> Optional[dict]:
    """One text -> tokens pair for the panel, from the first row with content."""
    if not column or column not in df.columns:
        return None

    for position in range(len(df)):
        value = df[column].iloc[position]
        if isinstance(value, str) and value.strip():
            tokens = tokenize(value)
            return {
                "column": column,
                "text": value[:400],
                "tokens": tokens[:60],
                "token_count": len(tokens),
                "truncated": len(tokens) > 60,
            }
    return None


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
        raise TokenizerError("No input data. Run the parent node first.")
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


def init_tokenizer_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer
    real column names before anything is configured."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except TokenizerError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_parquet_response(df, node_item.formData, out_doc)
    response["text_columns_available"] = text_like_columns(df)
    return response


def tokenizer(form_data: dict) -> dict:
    """Dispatcher entry (original_id: tokenizer)."""
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise TokenizerError("No input data. Connect this node to a text source first.")

        df = _read_parent_frame(node_item)
        # Built once and shared: in subword mode this is the BPE training pass,
        # and doing it again for the sample would double the node's run time.
        column = resolve_text_column(df, form_data)
        tokenize = build_tokenizer(df, column, form_data)

        df_out, stats = apply_tokenizer(df, form_data, tokenize=tokenize)
        out_doc = persist_node_parquet(node_item, df_out)

        result = _node_parquet_response(df_out, form_data, out_doc)
        result["token_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        sample = build_sample(df, column, tokenize)
        if sample is not None:
            result["sample"] = sample
        return result
    except NodeItem.DoesNotExist:
        raise TokenizerError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise TokenizerError("Parquet document for input data does not exist.")
    except TokenizerError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
