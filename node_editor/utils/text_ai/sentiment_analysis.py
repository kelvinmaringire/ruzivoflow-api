"""
Sentiment Analysis node — how positive or negative each row reads.

Standalone: a sentiment lexicon plus grammatical rules, run through spaCy. No
language model, no API key, no per-run cost, and the same answer every time.

Why spaCy rather than a regex over a word list
----------------------------------------------
The three things that actually decide a sentence's sentiment are all
grammatical, and spaCy's parse hands them over directly:

- **Negation** attaches through the dependency tree. In "I do not love this",
  ``not`` carries ``dep_ == "neg"`` with ``head`` = ``love``, so the flip lands
  on the word it belongs to. A fixed word-window would also flip "not" onto
  whatever happened to sit three tokens away.
- **Intensifiers** are ``advmod``/``amod`` children. "absolutely terrible"
  amplifies; "slightly annoying" damps. Again, attached rather than adjacent.
- **Lemmas** mean the lexicon holds ``love`` once instead of loved/loving/loves.

On top of that: a contrastive "but" makes the second clause carry the sentence
(VADER's rule, and it is right — "the food was great but the service was
appalling" is a complaint), SHOUTING amplifies, and exclamation marks amplify.

What it is not
--------------
A lexicon cannot read sarcasm, and it does not know your domain — "sick" is
praise in some registers and a complaint in others. ``extra_lexicon`` exists
for the second problem. For the first, and for anything where the wording is
genuinely idiosyncratic, Text Classification's ``examples`` method learns from
your own labelled text instead.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

SCALES = ("three", "five")
DEFAULT_SCALE = "three"

THREE_LABELS = ("Negative", "Neutral", "Positive")
FIVE_LABELS = ("Very Negative", "Negative", "Neutral", "Positive", "Very Positive")

DEFAULT_OUTPUT_COLUMN = "sentiment"

#: Below this absolute polarity a row reads as Neutral. Tuned against the
#: worked examples in the node's test data: high enough that "it was okay"
#: stays Neutral, low enough that "good" does not.
DEFAULT_NEUTRAL_BAND = 0.25
#: Five-point scale only: above this a row is Very Positive / Very Negative.
#: Sits in the gap the polarities actually leave — one strong word on its own
#: lands around 0.63-0.70 ("the service was terrible"), while an intensifier,
#: shouting or a pile-up of words clears 0.77 ("absolutely terrible"). Lower
#: than this and every ordinary complaint is filed as Very Negative, which
#: makes the five-point scale no more informative than the three-point one.
DEFAULT_STRONG_BAND = 0.72

#: The spaCy pipeline. Needs a real one — the lemmatizer and the parser are the
#: whole reason this node is not a regex.
DEFAULT_SPACY_MODEL = "en_core_web_md"
_MODEL_NAME = re.compile(r"^[a-z]{2,3}_[a-z0-9_]+$")

#: Squashing constant for the raw valence sum: x / sqrt(x² + α) maps an
#: unbounded sum onto (-1, 1). VADER uses 15, but its lexicon runs -4..+4 while
#: this one runs -1..+1 — carrying 15 across crushed every short review into
#: Neutral, including "the service was terrible". Sized for this scale instead:
#: one strong word clears the neutral band decisively, and it takes several to
#: approach the ends.
_SQUASH_ALPHA = 0.75

#: Negation flips a valence and damps it — "not great" is mildly negative, not
#: the mirror image of "great".
_NEGATION_SCALE = -0.74

#: Multipliers for a shouted word and for trailing exclamation marks.
_CAPS_BOOST = 1.35
_EXCLAMATION_BOOST = 0.24
_MAX_EXCLAMATIONS = 3

#: How much the clause before a contrastive "but" is discounted, and how much
#: the clause after it is amplified.
_PRE_CONTRAST = 0.4
_POST_CONTRAST = 1.6

MAX_TEXT_CHARS = 100_000
SAMPLE_TEXT_CHARS = 240
TOP_TERM_COUNT = 12


class SentimentAnalysisError(ValueError):
    """A configuration this node cannot run. Message is user-facing."""


# --------------------------------------------------------------------------- #
# Lexicon
# --------------------------------------------------------------------------- #

def _lexicon(*groups: Tuple[float, str]) -> Dict[str, float]:
    """Build the lemma -> valence map from whitespace-separated word groups."""
    table: Dict[str, float] = {}
    for valence, words in groups:
        for word in words.split():
            table[word] = valence
    return table


#: Lemma -> valence in [-1, 1]. Curated for the domains this node is aimed at:
#: product reviews, support tickets, surveys and social posts. Keyed by LEMMA,
#: so "loved" and "loving" both resolve through spaCy to "love".
#:
#: Deliberately compact rather than exhaustive. A word missing from here scores
#: zero, which is the honest answer for a lexicon — and `extra_lexicon` is the
#: supported way to add the vocabulary of a particular business.
SENTIMENT_LEXICON: Dict[str, float] = _lexicon(
    (0.95, """
        outstanding phenomenal exceptional superb flawless magnificent
        spectacular incredible fantastic marvelous perfect
    """),
    (0.85, """
        excellent brilliant wonderful amazing awesome delightful terrific
        fabulous love adore
    """),
    (0.7, """
        great impressive lovely enjoyable pleased delighted thrilled
        beautiful favourite favorite recommend
    """),
    (0.55, """
        good happy nice glad satisfied like helpful friendly reliable smooth
        quick fast easy clear polite professional responsive efficient
        comfortable generous grateful thank thanks appreciate
    """),
    (0.35, """
        fine decent reasonable pleasant useful handy solid steady
        improve improved better
    """),
    # Lukewarm on purpose. "It was okay" is the canonical Neutral review, and
    # anything much above this pushes it over the band into Positive.
    (0.2, """
        okay ok alright acceptable adequate fair functional passable
        tolerable sufficient
    """),
    (-0.2, """
        meh bland dull unremarkable underwhelming mediocre lacking
    """),
    (-0.35, """
        slow late delay delayed confusing awkward clunky inconvenient
        expensive pricey noisy cramped flimsy tedious annoying difficult
        hard complicated
    """),
    (-0.55, """
        bad poor unhappy disappointed disappointing unreliable rude unhelpful
        broken fault faulty problem issue complaint wrong fail failed
        dissatisfied frustrating frustrated uncomfortable
    """),
    (-0.7, """
        terrible awful horrible dreadful useless unacceptable defective
        damaged refuse ignore ignored abandon abandoned mislead misleading
        overcharge overcharged
    """),
    (-0.85, """
        appalling atrocious disgusting abysmal outrageous furious angry
        disgusted scam fraud cheat cheated worst hate
    """),
    (-0.95, """
        horrendous catastrophic despicable unbearable
    """),
)

#: Words that scale whatever they modify. Values are multipliers.
INTENSIFIERS: Dict[str, float] = {
    "absolutely": 1.5, "completely": 1.45, "extremely": 1.5, "incredibly": 1.45,
    "totally": 1.4, "utterly": 1.5, "thoroughly": 1.35, "genuinely": 1.25,
    "really": 1.3, "very": 1.3, "so": 1.25, "particularly": 1.25, "especially": 1.25,
    "highly": 1.3, "deeply": 1.3, "truly": 1.3, "quite": 1.15, "rather": 1.1,
    "pretty": 1.1, "fairly": 0.9, "somewhat": 0.7, "slightly": 0.6, "a_bit": 0.6,
    "marginally": 0.6, "barely": 0.5, "hardly": 0.5, "kind": 0.7, "sort": 0.7,
}

#: Negators spaCy does not tag with dep_="neg" — determiners and prepositions
#: that negate what follows them.
_LEXICAL_NEGATORS = frozenset({
    "no", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor",
    "without", "lack", "lacking", "cannot", "wont",
})

_CONTRAST_WORDS = frozenset({"but", "however", "although", "though", "yet", "except"})

#: Dependencies through which a modifier reaches the word it modifies.
_MODIFIER_DEPS = frozenset({"advmod", "amod", "npadvmod", "nmod"})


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


def resolve_scale(form_data: dict) -> str:
    scale = str(form_data.get("scale") or DEFAULT_SCALE).strip().lower()
    if scale not in SCALES:
        raise SentimentAnalysisError(
            f'Unknown sentiment scale "{scale}". Available: {", ".join(SCALES)}.'
        )
    return scale


def resolve_band(form_data: dict, key: str, default: float) -> float:
    try:
        band = float(form_data.get(key, default))
    except (TypeError, ValueError):
        return default
    return min(max(band, 0.0), 1.0)


def resolve_spacy_model(form_data: dict) -> str:
    """The pipeline name, checked for shape rather than for being installed.

    Whether a given model is on this server is an administrator's business;
    rejecting a plausible name here would only move the failure earlier without
    making it clearer.
    """
    model = str(form_data.get("spacy_model") or DEFAULT_SPACY_MODEL).strip()
    if not _MODEL_NAME.match(model):
        raise SentimentAnalysisError(
            f'"{model}" is not a spaCy model name. They look like en_core_web_md.'
        )
    return model


def resolve_lexicon(form_data: dict) -> Dict[str, float]:
    """The built-in lexicon with the user's own terms layered on top.

    Domain vocabulary is the lexicon's real weakness — "sick" and "wicked" are
    praise in some registers — so overriding a built-in word is allowed rather
    than merged.
    """
    extra = form_data.get("extra_lexicon")
    if not extra:
        return dict(SENTIMENT_LEXICON)
    if not isinstance(extra, dict):
        raise SentimentAnalysisError(
            "extra_lexicon must be a map of {word: score}, where score is between "
            "-1 (most negative) and 1 (most positive)."
        )

    table = dict(SENTIMENT_LEXICON)
    for word, score in extra.items():
        try:
            value = float(score)
        except (TypeError, ValueError):
            raise SentimentAnalysisError(
                f'extra_lexicon["{word}"] is "{score}", which is not a number '
                f"between -1 and 1."
            )
        table[str(word).strip().lower()] = min(max(value, -1.0), 1.0)
    return table


def text_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_text_column(df: pd.DataFrame, form_data: dict) -> str:
    """Which column to read. Prefers one called "text", as Text Loader makes."""
    requested = form_data.get("text_column")
    if requested:
        if requested not in df.columns:
            raise SentimentAnalysisError(
                f'Column "{requested}" is not in the input data. '
                f'Available: {", ".join(str(c) for c in df.columns)}.'
            )
        return str(requested)

    candidates = text_like_columns(df)
    if not candidates:
        raise SentimentAnalysisError("The input data has no text column to analyse.")
    return "text" if "text" in candidates else candidates[0]


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #

_MODEL_CACHE: Dict[str, Any] = {}


def load_spacy_model(model_name: str):
    """Load (and cache) a spaCy pipeline, or explain how to install it.

    Mirrors Text Embedding's loader deliberately — same failure, same wording
    shape, so an administrator who has fixed it once recognises it.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        import spacy
    except ImportError as exc:  # pragma: no cover - depends on the deployment
        raise SentimentAnalysisError(
            "The 'spacy' package is not installed on this server, so sentiment "
            "analysis is unavailable. Ask an administrator to install it."
        ) from exc

    try:
        nlp = spacy.load(model_name)
    except (OSError, IOError) as exc:
        raise SentimentAnalysisError(
            f'The spaCy model "{model_name}" is not installed on this server. An '
            f"administrator can install it with: python -m spacy download {model_name}."
        ) from exc

    if "parser" not in nlp.pipe_names and "senter" not in nlp.pipe_names:
        raise SentimentAnalysisError(
            f'The spaCy model "{model_name}" has no parser, so negation and '
            f"intensifiers cannot be attached to the words they modify. Use a "
            f"pipeline that includes one, such as {DEFAULT_SPACY_MODEL}."
        )

    _MODEL_CACHE[model_name] = nlp
    return nlp


# --------------------------------------------------------------------------- #
# Scoring one document
# --------------------------------------------------------------------------- #

def _is_negated(token) -> bool:
    """True when this token is negated by one of its own children.

    Uses the parse rather than a window: in "I do not love this product", the
    ``neg`` child hangs off ``love``, so the flip lands on the sentiment word
    and not on whatever sits nearby.
    """
    for child in token.children:
        if child.dep_ == "neg":
            return True
        if child.lower_ in _LEXICAL_NEGATORS:
            return True
    # "never worked", "no problem" — the negator can be a sibling attached to
    # this token's head rather than a child of the token itself.
    head = token.head
    if head is not token:
        for child in head.children:
            if child.i < token.i and (
                child.dep_ == "neg" or child.lower_ in _LEXICAL_NEGATORS
            ):
                return True
    return False


def _intensity(token, intensifiers: Dict[str, float]) -> float:
    """The combined multiplier from this token's modifiers."""
    multiplier = 1.0
    for child in token.children:
        if child.dep_ in _MODIFIER_DEPS:
            multiplier *= intensifiers.get(child.lower_, 1.0)
    return multiplier


def _contrast_index(doc) -> Optional[int]:
    """Position of a contrastive conjunction, if the sentence pivots on one."""
    for token in doc:
        if token.lower_ in _CONTRAST_WORDS and token.i > 0:
            return token.i
    return None


def score_document(
    doc, lexicon: Dict[str, float], intensifiers: Dict[str, float],
) -> Tuple[float, List[dict]]:
    """Raw (unsquashed) valence for one parsed document, plus what drove it."""
    contrast_at = _contrast_index(doc)
    total = 0.0
    terms: List[dict] = []

    for token in doc:
        base = lexicon.get(token.lemma_.lower())
        if base is None:
            base = lexicon.get(token.lower_)
        if base is None:
            continue

        value = base * _intensity(token, intensifiers)

        negated = _is_negated(token)
        if negated:
            value *= _NEGATION_SCALE

        if token.is_upper and len(token) > 2:
            value *= _CAPS_BOOST

        # "great, but slow" is a complaint: the clause after the pivot is what
        # the writer actually means.
        if contrast_at is not None:
            value *= _PRE_CONTRAST if token.i < contrast_at else _POST_CONTRAST

        total += value
        terms.append({
            "term": token.text,
            "lemma": token.lemma_.lower(),
            "score": round(value, 4),
            "negated": negated,
        })

    exclamations = min(
        sum(1 for token in doc if token.text == "!"), _MAX_EXCLAMATIONS,
    )
    # Amplifies whatever is already there rather than adding a direction of its
    # own: "!" makes praise louder and a complaint angrier.
    if exclamations and total:
        total *= 1 + (_EXCLAMATION_BOOST * exclamations)

    return total, terms


def squash(total: float) -> float:
    """Map an unbounded valence sum onto (-1, 1)."""
    if total == 0:
        return 0.0
    return float(total / math.sqrt((total * total) + _SQUASH_ALPHA))


def label_for(polarity: float, scale: str, neutral_band: float, strong_band: float) -> str:
    magnitude = abs(polarity)
    if magnitude < neutral_band:
        return "Neutral"
    positive = polarity > 0
    if scale == "five" and magnitude >= strong_band:
        return "Very Positive" if positive else "Very Negative"
    return "Positive" if positive else "Negative"


def confidence_for(polarity: float, label: str, neutral_band: float) -> float:
    """How strongly the text supports the label it was given, in 0.5..1.

    Reported as a confidence rather than the signed polarity because that is
    what a sentiment column is usually read as — "Neutral 0.61" should mean
    "fairly sure this is neutral", not "slightly positive".
    """
    magnitude = abs(polarity)
    if label == "Neutral":
        share = 1.0 - (magnitude / neutral_band) if neutral_band else 1.0
    else:
        span = 1.0 - neutral_band
        share = (magnitude - neutral_band) / span if span else 1.0
    return round(0.5 + (0.5 * min(max(share, 0.0), 1.0)), 4)


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

def analyse_texts(
    texts: Sequence[str],
    *,
    nlp,
    lexicon: Dict[str, float],
    intensifiers: Dict[str, float],
    scale: str,
    neutral_band: float,
    strong_band: float,
) -> Tuple[List[str], List[float], List[float], List[List[dict]]]:
    """Label, confidence, polarity and driving terms for every text."""
    prepared = [
        (text[:MAX_TEXT_CHARS] if isinstance(text, str) else "") for text in texts
    ]

    labels: List[str] = []
    confidences: List[float] = []
    polarities: List[float] = []
    drivers: List[List[dict]] = []

    for doc in nlp.pipe(prepared, batch_size=64):
        total, terms = score_document(doc, lexicon, intensifiers)
        polarity = squash(total)
        label = label_for(polarity, scale, neutral_band, strong_band)
        labels.append(label)
        confidences.append(confidence_for(polarity, label, neutral_band))
        polarities.append(round(polarity, 4))
        drivers.append(terms)

    return labels, confidences, polarities, drivers


def apply_sentiment_analysis(
    df: pd.DataFrame, form_data: dict,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Score the chosen column. Returns the frame and its stats.

    Pure apart from loading the spaCy pipeline, so a Save Code export runs this
    exact function rather than a paraphrase of it.
    """
    scale = resolve_scale(form_data)
    column = resolve_text_column(df, form_data)
    lexicon = resolve_lexicon(form_data)
    model_name = resolve_spacy_model(form_data)
    neutral_band = resolve_band(form_data, "neutral_band", DEFAULT_NEUTRAL_BAND)
    strong_band = resolve_band(form_data, "strong_band", DEFAULT_STRONG_BAND)
    output_column = str(form_data.get("output_column") or DEFAULT_OUTPUT_COLUMN)
    include_score = _as_bool(form_data.get("include_score"), True)
    include_polarity = _as_bool(form_data.get("include_polarity"), True)

    nlp = load_spacy_model(model_name)

    labels, confidences, polarities, drivers = analyse_texts(
        list(df[column]),
        nlp=nlp,
        lexicon=lexicon,
        intensifiers=INTENSIFIERS,
        scale=scale,
        neutral_band=neutral_band,
        strong_band=strong_band,
    )

    out = df.copy()
    out[output_column] = labels
    if include_score:
        out[f"{output_column}_score"] = confidences
    if include_polarity:
        out[f"{output_column}_polarity"] = polarities

    counts = Counter(labels)
    ordered = FIVE_LABELS if scale == "five" else THREE_LABELS
    scored = [p for p in polarities if p != 0]

    driver_counts: Counter = Counter()
    for terms in drivers:
        for term in terms:
            driver_counts[term["lemma"]] += 1

    stats: Dict[str, Any] = {
        "scale": scale,
        "model": model_name,
        "text_column": column,
        "output_column": output_column,
        "labels": list(ordered),
        "label_counts": {label: int(counts.get(label, 0)) for label in ordered},
        "rows": int(len(df)),
        "neutral_band": neutral_band,
        "mean_polarity": round(sum(polarities) / len(polarities), 4) if polarities else 0.0,
        # A row with no lexicon word at all is Neutral by default rather than
        # by measurement, and a table full of them means the lexicon does not
        # cover this vocabulary — worth saying out loud.
        "rows_without_sentiment_words": int(len(polarities) - len(scored)),
        "top_terms": [
            {"term": term, "count": int(count)}
            for term, count in driver_counts.most_common(TOP_TERM_COUNT)
        ],
    }
    if scale == "five":
        stats["strong_band"] = strong_band

    stats["sample"] = build_sample(
        list(df[column]), labels, confidences, polarities, drivers, column,
    )
    return out, stats


def build_sample(
    texts: Sequence[str],
    labels: Sequence[str],
    confidences: Sequence[float],
    polarities: Sequence[float],
    drivers: Sequence[List[dict]],
    column: str,
) -> Optional[dict]:
    """One scored row for the panel, with the words that drove it.

    The driving terms are the difference between "it said Negative" and being
    able to see that it said Negative because of one word you would not have
    counted.
    """
    for position, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            continue
        return {
            "column": column,
            "text": text[:SAMPLE_TEXT_CHARS],
            "label": labels[position],
            "score": confidences[position],
            "polarity": polarities[position],
            "terms": drivers[position][:10],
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
        raise SentimentAnalysisError("No input data. Run the parent node first.")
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


def init_sentiment_analysis_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer
    real column names before anything is configured."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except SentimentAnalysisError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_parquet_response(df, node_item.formData, out_doc)
    response["text_columns_available"] = text_like_columns(df)
    return response


def sentiment_analysis(form_data: dict) -> dict:
    """Dispatcher entry (original_id: sentiment_analysis)."""
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise SentimentAnalysisError(
                "No input data. Connect this node to a text source first."
            )

        df = _read_parent_frame(node_item)
        df_out, stats = apply_sentiment_analysis(df, form_data)
        out_doc = persist_node_parquet(node_item, df_out)

        result = _node_parquet_response(df_out, form_data, out_doc)
        sample = stats.pop("sample", None)
        result["sentiment_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        if sample is not None:
            result["sample"] = sample
        return result
    except NodeItem.DoesNotExist:
        raise SentimentAnalysisError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise SentimentAnalysisError("Parquet document for input data does not exist.")
    except SentimentAnalysisError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
