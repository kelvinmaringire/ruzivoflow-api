"""
Text Cleaner node — strip the noise out of raw text before NLP or ML sees it.

Twelve cleaning operations, all off by default, each a checkbox on the panel.
They are NOT applied in the order the user ticked them: order matters here and
getting it wrong quietly ruins the output, so the node applies whichever are
enabled in one fixed, safe sequence (EXECUTION_ORDER below) and the panel does
not offer to reorder them. Two examples of why:

- Remove HTML has to run before Remove special characters. The other way
  round, "<p>one</p>" has already lost its angle brackets by the time the tag
  stripper looks for them, and comes out as "p one p" — the markup turned into
  words instead of disappearing.
- Lowercase has to run before Remove stopwords, or a sentence-initial "The"
  does not match the (lowercase) stopword list and stays in.

Everything here is regex and stdlib ``unicodedata`` — no NLP package. The
stopword list is a plain frozenset in this module rather than spaCy's, which
keeps the node's import cost at zero and, more usefully, keeps a Save Code
export of a workflow runnable with nothing but pandas installed.

The node reads its parent's parquet, cleans the chosen columns and writes its
own parquet, exactly like Cleaning and Filter do.
"""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

#: Every operation the node offers, in the order it applies them. The panel
#: renders its checkboxes in this order too, so what the user reads top to
#: bottom is what actually happens to their text.
EXECUTION_ORDER = (
    "remove_html",
    "normalize_unicode",
    "remove_urls",
    "remove_emails",
    "remove_emojis",
    "strip_accents",
    "lowercase",
    "remove_punctuation",
    "remove_special_characters",
    "remove_stopwords",
    "collapse_spaces",
    "normalize_whitespace",
)
OPERATIONS = frozenset(EXECUTION_ORDER)

OUTPUT_MODES = ("replace", "new_column")
DEFAULT_OUTPUT_MODE = "replace"
DEFAULT_OUTPUT_SUFFIX = "_clean"

#: Characters of the before/after example the panel shows.
SAMPLE_CHARS = 400


# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# script/style hold code, not prose — their CONTENT has to go, not just their tags.
_HTML_SCRIPT_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]+>")

_URL = re.compile(r"""(?i)\b(?:https?://|ftp://|www\.)[^\s<>"']+""")
_EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w-]+\.[\w.-]*[\w]\b")

#: Pictographs, symbols, flags, variation selectors and the zero-width joiner
#: that glues multi-part emoji together. The plain-text arrow block
#: (U+2190-21FF) is deliberately left out — those are typography rather than
#: emoji, and "Remove special characters" is the checkbox for them. The
#: emoji-presentation arrows that live in U+2B00-2BFF are included.
_EMOJI = re.compile(
    "["
    "\U0001f300-\U0001f5ff"
    "\U0001f600-\U0001f64f"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001faff"
    "\U0001f1e6-\U0001f1ff"
    "\U00002600-\U000026ff"  # misc symbols
    "\U00002700-\U000027bf"  # dingbats
    "\U00002b00-\U00002bff"  # misc symbols and arrows
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0000200d"  # zero-width joiner
    "]+"
)

#: An apostrophe between two word characters, straight or curly. Removed rather
#: than spaced so "don't" becomes "dont" — spacing it would leave a meaningless
#: one-letter "t" token for whatever runs downstream.
_INTRA_WORD_APOSTROPHE = re.compile("(?<=\\w)['\u2018\u2019\u02bc](?=\\w)")

_HORIZONTAL_SPACE = re.compile(r"[ \t]+")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)

#: English stopwords. Kept here rather than pulled from spaCy/NLTK so the node
#: needs no model download and an exported script needs no extra dependency.
#: Contractions are listed both with and without the apostrophe, because
#: Remove punctuation (which runs first) turns "don't" into "dont".
STOPWORDS_EN = frozenset("""
a about above after again against all am an and any are aren arent as at
be because been before being below between both but by
can cannot could couldn couldnt
did didn didnt do does doesn doesnt doing don dont down during
each few for from further
had hadn hadnt has hasn hasnt have haven havent having he her here hers
herself him himself his how
i if in into is isn isnt it its itself
just
me more most mustn mustnt my myself
no nor not now
of off on once only or other ought our ours ourselves out over own
same shan shant she should shouldn shouldnt so some such
than that the their theirs them themselves then there these they this those
through to too
under until up
very
was wasn wasnt we were weren werent what when where which while who whom why
will with won wont would wouldn wouldnt
you your yours yourself yourselves
""".split())


class TextCleanerError(ValueError):
    """A configuration this node cannot run. Message is user-facing."""


# --------------------------------------------------------------------------- #
# The operations
# --------------------------------------------------------------------------- #

def remove_html(text: str) -> str:
    """Drop tags, comments and script/style bodies, then decode entities.

    Tags become a space rather than nothing: "<p>one</p><p>two</p>" is two
    words, and closing them up would produce "onetwo". Entity decoding comes
    last so "&lt;" arrives as a literal "<" instead of being re-eaten as a tag.
    """
    text = _HTML_COMMENT.sub(" ", text)
    text = _HTML_SCRIPT_STYLE.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    return html.unescape(text)


def normalize_unicode(text: str) -> str:
    """NFKC: fold full-width letters, ligatures and superscripts to plain forms.

    Note that this leaves curly quotes and dashes alone — they are not
    compatibility-equivalent to their ASCII lookalikes, so NFKC keeps them.
    Remove punctuation is what takes those out.
    """
    return unicodedata.normalize("NFKC", text)


def remove_urls(text: str) -> str:
    return _URL.sub(" ", text)


def remove_emails(text: str) -> str:
    return _EMAIL.sub(" ", text)


def remove_emojis(text: str) -> str:
    return _EMOJI.sub(" ", text)


def strip_accents(text: str) -> str:
    """Decompose, then drop the combining marks — café becomes cafe."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def lowercase(text: str) -> str:
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Punctuation out, intra-word apostrophes closed up rather than spaced."""
    text = _INTRA_WORD_APOSTROPHE.sub("", text)
    return "".join(
        " " if unicodedata.category(ch).startswith("P") else ch
        for ch in text
    )


def remove_special_characters(text: str) -> str:
    """Keep letters, digits and whitespace; everything else becomes a space.

    Uses ``str.isalnum``, which is Unicode-aware — so this strips $, +, © and
    the arrows the emoji pattern deliberately left alone, without also
    destroying accented or non-Latin letters the user may still want.
    """
    return "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text)


def remove_stopwords(text: str, stopwords: frozenset) -> str:
    """Drop stopword tokens. Comparison is case-insensitive, so this works
    whether or not Lowercase is also ticked."""
    return " ".join(word for word in text.split() if word.lower() not in stopwords)


def collapse_spaces(text: str) -> str:
    """Runs of spaces/tabs become one. Line breaks survive, so paragraph
    structure is kept — use Normalize whitespace to flatten that too."""
    return _TRAILING_SPACE.sub("", _HORIZONTAL_SPACE.sub(" ", text))


def normalize_whitespace(text: str) -> str:
    """Every run of whitespace, newlines included, becomes a single space."""
    return " ".join(text.split())


#: Operations that need nothing but the text itself.
_SIMPLE_OPERATIONS = {
    "remove_html": remove_html,
    "normalize_unicode": normalize_unicode,
    "remove_urls": remove_urls,
    "remove_emails": remove_emails,
    "remove_emojis": remove_emojis,
    "strip_accents": strip_accents,
    "lowercase": lowercase,
    "remove_punctuation": remove_punctuation,
    "remove_special_characters": remove_special_characters,
    "collapse_spaces": collapse_spaces,
    "normalize_whitespace": normalize_whitespace,
}


def clean_text(text: str, operations: List[str], stopwords: frozenset) -> str:
    """Apply ``operations`` (already ordered by resolve_operations) to one value."""
    for name in operations:
        if name == "remove_stopwords":
            text = remove_stopwords(text, stopwords)
        else:
            text = _SIMPLE_OPERATIONS[name](text)
    return text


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


def _name_list(raw: Any) -> List[str]:
    """A list of names from either a real list or a comma/newline-separated string."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in re.split(r"[,\n;]+", raw) if part.strip()]
    if isinstance(raw, (list, tuple, set)):
        return [str(part).strip() for part in raw if part is not None and str(part).strip()]
    return []


def resolve_operations(form_data: dict) -> List[str]:
    """The enabled operations, in EXECUTION_ORDER.

    Accepts either the panel's ``operations`` map ({"lowercase": true, ...}) or
    a bare list of names, so an AI-written node that sends ``["lowercase"]``
    works as well as the panel's own shape. Unknown names are rejected rather
    than ignored — a typo like "remove_url" would otherwise silently do
    nothing and look like the node is broken.
    """
    raw = form_data.get("operations")
    if raw is None:
        return []

    if isinstance(raw, dict):
        requested = {str(name) for name, on in raw.items() if _as_bool(on)}
    elif isinstance(raw, (list, tuple, set)):
        requested = {str(name) for name in raw}
    else:
        raise TextCleanerError(
            "operations must be a map of {operation: true/false} or a list of operation names."
        )

    unknown = sorted(requested - OPERATIONS)
    if unknown:
        raise TextCleanerError(
            f"Unknown cleaning operation(s): {', '.join(unknown)}. "
            f"Available: {', '.join(EXECUTION_ORDER)}."
        )
    return [name for name in EXECUTION_ORDER if name in requested]


def resolve_stopwords(form_data: dict) -> frozenset:
    """The built-in English list plus anything the user added, all lowercased."""
    extra = {word.lower() for word in _name_list(form_data.get("extra_stopwords"))}
    return STOPWORDS_EN | extra if extra else STOPWORDS_EN


def text_like_columns(df: pd.DataFrame) -> List[str]:
    """Columns that hold text, which is all this node can act on."""
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_target_columns(df: pd.DataFrame, form_data: dict) -> List[str]:
    """Which columns to clean. No choice means every text column.

    A named column that is not in the frame is an error rather than a silent
    skip: it usually means an upstream rename, and cleaning nothing at all is
    not something the user would notice until much later.
    """
    requested = _name_list(form_data.get("text_columns"))
    if not requested:
        return text_like_columns(df)

    missing = [column for column in requested if column not in df.columns]
    if missing:
        raise TextCleanerError(
            f"Column(s) not found in the input data: {', '.join(missing)}. "
            f"Available: {', '.join(str(c) for c in df.columns)}."
        )
    return requested


def resolve_output(form_data: dict) -> Tuple[str, str]:
    """(output_mode, suffix). An unknown mode falls back to replacing in place."""
    mode = str(form_data.get("output_mode") or DEFAULT_OUTPUT_MODE).strip().lower()
    if mode not in OUTPUT_MODES:
        mode = DEFAULT_OUTPUT_MODE
    suffix = str(form_data.get("output_suffix") or DEFAULT_OUTPUT_SUFFIX)
    return mode, suffix


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

def _clean_series(series: pd.Series, operations: List[str], stopwords: frozenset) -> pd.Series:
    """Clean one column, leaving nulls as nulls rather than the string "nan"."""
    def _clean(value):
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return value
        return clean_text(str(value), operations, stopwords)

    return series.map(_clean)


def _measure(df: pd.DataFrame, columns: List[str]) -> int:
    """Total characters across the given columns, nulls counted as nothing."""
    total = 0
    for column in columns:
        total += int(df[column].fillna("").astype(str).str.len().sum())
    return total


def apply_text_cleaner(df: pd.DataFrame, form_data: dict) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean the configured columns of ``df``. Returns the frame and its stats.

    Pure: no Document or NodeItem involved, so the Save Code export runs this
    exact function rather than a paraphrase of it.
    """
    operations = resolve_operations(form_data)
    columns = resolve_target_columns(df, form_data)
    stopwords = resolve_stopwords(form_data)
    mode, suffix = resolve_output(form_data)

    out = df.copy()
    if not columns:
        return out, {
            "operations": operations,
            "columns_cleaned": [],
            "output_mode": mode,
            "characters_before": 0,
            "characters_after": 0,
            "characters_removed": 0,
            "message": "No text columns to clean.",
        }

    characters_before = _measure(out, columns)

    written: List[str] = []
    for column in columns:
        cleaned = _clean_series(out[column], operations, stopwords)
        target = f"{column}{suffix}" if mode == "new_column" else column
        out[target] = cleaned
        written.append(target)

    characters_after = _measure(out, written)

    return out, {
        "operations": operations,
        "columns_cleaned": columns,
        "output_columns": written,
        "output_mode": mode,
        "characters_before": characters_before,
        "characters_after": characters_after,
        "characters_removed": characters_before - characters_after,
    }


def build_sample(before: pd.DataFrame, after: pd.DataFrame, stats: Dict[str, Any]) -> Optional[dict]:
    """One before/after pair for the panel, from the first row that has text.

    This node's whole value is visible in a single example, and a table of
    cleaned cells does not show what was taken out — the original is gone from
    it by definition.
    """
    columns = stats.get("columns_cleaned") or []
    output_columns = stats.get("output_columns") or columns
    if not columns:
        return None

    source, target = columns[0], output_columns[0]
    for position in range(len(before)):
        original = before[source].iloc[position]
        if isinstance(original, str) and original.strip():
            return {
                "column": str(source),
                "before": original[:SAMPLE_CHARS],
                "after": str(after[target].iloc[position] or "")[:SAMPLE_CHARS],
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
        raise TextCleanerError("No input data. Run the parent node first.")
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


def init_text_cleaner_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer its
    real column names before anything has been configured."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except TextCleanerError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_parquet_response(df, node_item.formData, out_doc)
    response["text_columns_available"] = text_like_columns(df)
    return response


def text_cleaner(form_data: dict) -> dict:
    """Dispatcher entry (original_id: text_cleaner)."""
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise TextCleanerError(
                "No input data. Connect this node to a text source first."
            )

        df = _read_parent_frame(node_item)
        df_out, stats = apply_text_cleaner(df, form_data)
        out_doc = persist_node_parquet(node_item, df_out)

        result = _node_parquet_response(df_out, form_data, out_doc)
        result["clean_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        sample = build_sample(df, df_out, stats)
        if sample is not None:
            result["sample"] = sample
        return result
    except NodeItem.DoesNotExist:
        raise TextCleanerError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise TextCleanerError("Parquet document for input data does not exist.")
    except TextCleanerError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
