"""
Named Entity Recognition node — pull the names out of the text.

"President Emmerson Mnangagwa visited Harare on Monday." becomes three facts:
a PERSON, a LOCATION and a DATE, each with the characters it came from. That is
the difference between a column of prose and a column you can group, filter and
chart.

Standalone and offline: spaCy's own NER pipeline, no language model, no API
key, no per-row cost.

Three shapes of answer
----------------------
The same entities, laid out for three different next nodes:

- ``entities`` — one row per entity, the structured table. This is the one that
  feeds Aggregation ("how often is each organisation mentioned?").
- ``columns`` — the input table unchanged, plus one column per entity type.
  This is the one that keeps the row count, so it can be joined, filtered or
  charted against whatever else the row already holds.
- ``annotated`` — the input table plus the text with the entities marked in
  place, ``[Harare](LOCATION)``. This is the one for reading.

About the type names
--------------------
spaCy answers in its own vocabulary, which is finer-grained than most people
want: ``GPE`` for countries and cities, ``LOC`` for mountains and rivers,
``FAC`` for buildings and airports. All three are what a person means by
"location", so this node folds them together and reports ``LOCATION`` — and
``ORG`` is reported as ``ORGANIZATION`` for the same reason. Anyone who needs
the distinction back can switch the labels to spaCy's own.

Where it will let you down, and what to do about it
---------------------------------------------------
The model learned English news text. It is very good on the names that appear
in English news text and unreliable on the ones that do not — Zimbabwean
surnames, local companies, local currency. ``Tendai Mabhena`` comes back as an
ORGANIZATION called ``Mabhena``; ``ZWL 3,000`` is not recognised as money at
all. No amount of configuration fixes a model's training data, so this node
takes a list of your own phrases instead, and those win over whatever the model
thought. That is the escape hatch, and on local data it is not optional.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

#: Pipelines the panel offers. Any spaCy-shaped name is accepted; this is a
#: list of suggestions, not a whitelist.
SPACY_MODELS = ("en_core_web_md", "en_core_web_lg", "en_core_web_sm")

#: Overridable so a deployment shipping a different pipeline can make it the
#: default without every saved node having to name it.
DEFAULT_SPACY_MODEL = os.getenv("SPACY_NER_MODEL", "en_core_web_md")

#: spaCy's own naming convention: language code, then the pipeline name.
_MODEL_NAME = re.compile(r"^[a-z]{2,3}_[a-z0-9_]+$")

#: Only the components NER needs. The parser and lemmatizer cost time and
#: change nothing about the entities; tok2vec is what the NER head reads from,
#: so dropping it would leave nothing to recognise with.
_KEEP_PIPES = frozenset({"tok2vec", "transformer", "ner"})

#: spaCy label -> the name this node reports.
#:
#: Three of spaCy's labels collapse into LOCATION: GPE (countries, cities,
#: states), LOC (mountains, rivers, regions) and FAC (buildings, airports,
#: roads). They are different things to a linguist and the same thing to
#: someone asking "where". CARDINAL is reported as NUMBER because that is what
#: it is, and NORP — nationalities, religious and political groups — as GROUP.
LABEL_NAMES: Dict[str, str] = {
    "PERSON": "PERSON",
    "ORG": "ORGANIZATION",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "LOCATION",
    "DATE": "DATE",
    "TIME": "TIME",
    "MONEY": "MONEY",
    "PERCENT": "PERCENT",
    "PRODUCT": "PRODUCT",
    "EVENT": "EVENT",
    "WORK_OF_ART": "WORK_OF_ART",
    "LAW": "LAW",
    "LANGUAGE": "LANGUAGE",
    "NORP": "GROUP",
    "QUANTITY": "QUANTITY",
    "ORDINAL": "ORDINAL",
    "CARDINAL": "NUMBER",
}

#: Every type this node can report, in the order the panel lists them.
ENTITY_TYPES: Tuple[str, ...] = (
    "PERSON", "ORGANIZATION", "LOCATION", "DATE", "TIME", "MONEY", "PERCENT",
    "PRODUCT", "EVENT", "GROUP", "WORK_OF_ART", "LAW", "LANGUAGE", "QUANTITY",
    "ORDINAL", "NUMBER",
)

#: On by default: the nine types that are usually what someone means by "the
#: entities". The rest are available and off, because NUMBER and ORDINAL fire
#: on every "3,000" and "first" in the corpus and bury the names.
DEFAULT_ENTITY_TYPES: Tuple[str, ...] = (
    "PERSON", "ORGANIZATION", "LOCATION", "DATE", "TIME", "MONEY", "PERCENT",
    "PRODUCT", "EVENT",
)

OUTPUT_MODES = ("entities", "columns", "annotated")
DEFAULT_OUTPUT_MODE = "entities"

DEFAULT_COLUMN_PREFIX = "entity_"
DEFAULT_ANNOTATED_COLUMN = "annotated_text"
COUNT_COLUMN = "entity_count"

#: How several entities of one type are joined together in ``columns`` mode.
VALUE_SEPARATOR = "; "

#: Rows per ``nlp.pipe`` batch — spaCy's own order of magnitude.
NER_BATCH_SIZE = 50

#: Longer than this and the row is truncated before it reaches spaCy, which
#: raises above its own ``max_length`` rather than degrading. A cell this long
#: is a document that belongs in a Text Loader split.
MAX_TEXT_CHARS = 100_000

#: How many entities the panel lists, and how long a sample row may be.
TOP_ENTITY_COUNT = 10
SAMPLE_ROW_COUNT = 3
SAMPLE_TEXT_CHARS = 240

#: Custom phrases are matched case-insensitively unless asked otherwise, so one
#: pattern covers "Econet Wireless" and "ECONET WIRELESS".
DEFAULT_CASE_SENSITIVE = False


class NERError(ValueError):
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


def resolve_spacy_model(form_data: dict) -> str:
    """Which pipeline to load. Whether it is actually installed — and whether
    it can do NER at all — is decided by ``load_spacy_model``."""
    model = str(form_data.get("spacy_model") or DEFAULT_SPACY_MODEL).strip().lower()
    if not _MODEL_NAME.match(model):
        raise NERError(
            f'"{model}" is not a spaCy model name. Expected something like '
            f'{", ".join(SPACY_MODELS)}.'
        )
    return model


def resolve_output_mode(form_data: dict) -> str:
    mode = str(form_data.get("output_mode") or DEFAULT_OUTPUT_MODE).strip().lower()
    if mode not in OUTPUT_MODES:
        raise NERError(
            f'Unknown output shape "{mode}". Available: {", ".join(OUTPUT_MODES)}.'
        )
    return mode


def resolve_entity_types(form_data: dict) -> Tuple[str, ...]:
    """Which types to keep, in this node's own vocabulary.

    An empty list means the default nine rather than nothing at all: a node
    configured to find no entities is never what anyone meant, and returning an
    empty table for it would look like the model failing.
    """
    raw = form_data.get("entity_types")
    if raw is None or raw == "":
        return DEFAULT_ENTITY_TYPES
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",")]
    if not isinstance(raw, (list, tuple)):
        raise NERError(
            "Entity types must be a list, for example "
            '["PERSON", "ORGANIZATION", "LOCATION"].'
        )

    chosen: List[str] = []
    for entry in raw:
        name = str(entry or "").strip().upper()
        if not name:
            continue
        if name not in ENTITY_TYPES:
            # Reaching for spaCy's own label is the likeliest way to get here,
            # so say what this node calls that thing rather than only listing
            # sixteen names and leaving the reader to spot the difference.
            hint = (
                f" This node reports spaCy's {name} as {LABEL_NAMES[name]}."
                if name in LABEL_NAMES else ""
            )
            raise NERError(
                f'Unknown entity type "{name}".{hint} '
                f'Available: {", ".join(ENTITY_TYPES)}.'
            )
        if name not in chosen:
            chosen.append(name)
    return tuple(chosen) or DEFAULT_ENTITY_TYPES


def resolve_extra_entities(form_data: dict) -> Tuple[Tuple[str, str], ...]:
    """Phrases the model is not expected to know, and what they are.

    Accepts ``[{"text": "Econet Wireless", "type": "ORGANIZATION"}]`` or the
    shorthand ``{"Econet Wireless": "ORGANIZATION"}``. The type is free text
    rather than one of this node's own: someone tagging their product range
    wants PRODUCT_LINE, and refusing that would send them to a Python node to
    do something this node is already doing.
    """
    raw = form_data.get("extra_entities")
    if not raw:
        return ()

    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        items = []
        for entry in raw:
            if isinstance(entry, dict):
                items.append((entry.get("text"), entry.get("type")))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                items.append((entry[0], entry[1]))
            else:
                raise NERError(
                    "Each custom entity needs a phrase and a type, for example "
                    '{"text": "Econet Wireless", "type": "ORGANIZATION"}.'
                )
    else:
        raise NERError(
            "Custom entities must be a list of phrases and types, for example "
            '[{"text": "Econet Wireless", "type": "ORGANIZATION"}].'
        )

    patterns: List[Tuple[str, str]] = []
    seen = set()
    for phrase, label in items:
        text = str(phrase or "").strip()
        entity_type = str(label or "").strip().upper()
        if not text:
            continue
        if not entity_type:
            raise NERError(f'Custom entity "{text}" has no type.')
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        patterns.append((text, entity_type))
    return tuple(patterns)


def text_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_text_column(df: pd.DataFrame, form_data: dict) -> str:
    """Which column holds the prose. Prefers one called "text"."""
    requested = form_data.get("text_column")
    if requested:
        if requested not in df.columns:
            raise NERError(
                f'Column "{requested}" is not in the input data. '
                f'Available: {", ".join(str(c) for c in df.columns)}.'
            )
        return str(requested)

    candidates = text_like_columns(df)
    if not candidates:
        raise NERError("The input data has no text column to read.")
    return "text" if "text" in candidates else candidates[0]


def canonical_type(spacy_label: str) -> str:
    """This node's name for a spaCy label. Unknown labels pass through, so a
    custom or non-English pipeline still reports something usable."""
    return LABEL_NAMES.get(spacy_label, spacy_label)


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #

_MODEL_CACHE: Dict[str, Any] = {}


def load_spacy_model(model_name: str):
    """Load (and cache) a spaCy pipeline, or explain how to install it.

    Mirrors Text Embedding's and Sentiment Analysis's loaders deliberately —
    same failure, same wording shape, so an administrator who has fixed it once
    recognises it.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        import spacy
    except ImportError as exc:  # pragma: no cover - depends on the deployment
        raise NERError(
            "The 'spacy' package is not installed on this server, so entity "
            "recognition is unavailable. Ask an administrator to install it."
        ) from exc

    try:
        nlp = spacy.load(model_name)
    except (OSError, IOError) as exc:
        raise NERError(
            f'The spaCy model "{model_name}" is not installed on this server. An '
            f"administrator can install it with: python -m spacy download {model_name}."
        ) from exc

    if "ner" not in nlp.pipe_names:
        raise NERError(
            f'The spaCy pipeline "{model_name}" has no entity recogniser, so it '
            f"cannot find entities. Use one that does, such as {DEFAULT_SPACY_MODEL}."
        )

    _MODEL_CACHE[model_name] = nlp
    return nlp


def build_phrase_matcher(nlp, patterns: Sequence[Tuple[str, str]], case_sensitive: bool):
    """A matcher for the caller's own phrases, keyed by entity type.

    ``nlp.make_doc`` rather than ``nlp()`` — the patterns only need tokenising,
    and running the whole pipeline over a list of names is wasted work.
    """
    if not patterns:
        return None

    from spacy.matcher import PhraseMatcher

    matcher = PhraseMatcher(nlp.vocab, attr="ORTH" if case_sensitive else "LOWER")
    grouped: Dict[str, List[str]] = {}
    for phrase, entity_type in patterns:
        grouped.setdefault(entity_type, []).append(phrase)
    for entity_type, phrases in grouped.items():
        matcher.add(entity_type, [nlp.make_doc(phrase) for phrase in phrases])
    return matcher


def entities_in(doc, matcher, keep: Sequence[str], use_spacy_labels: bool) -> List[dict]:
    """Every entity in one document, custom phrases first.

    Custom matches are placed before the model's and overlapping model spans
    are dropped. That order is the whole point of the feature: someone adding
    "Tendai Mabhena" as a PERSON is correcting the model, so the correction has
    to beat the ORGANIZATION the model found inside the same words.

    Custom types are not filtered by ``keep`` — asking for a phrase by name is
    a stronger statement than any type checkbox.
    """
    found: List[dict] = []
    taken: List[Tuple[int, int]] = []

    if matcher is not None:
        for match_id, start, end in matcher(doc):
            span = doc[start:end]
            found.append({
                "entity": span.text,
                "entity_type": doc.vocab.strings[match_id],
                "start_char": span.start_char,
                "end_char": span.end_char,
                "source": "custom",
            })
            taken.append((span.start_char, span.end_char))

    for ent in doc.ents:
        if canonical_type(ent.label_) not in keep:
            continue
        if any(ent.start_char < end and start < ent.end_char for start, end in taken):
            continue
        found.append({
            "entity": ent.text,
            "entity_type": ent.label_ if use_spacy_labels else canonical_type(ent.label_),
            "start_char": ent.start_char,
            "end_char": ent.end_char,
            "source": "model",
        })

    found.sort(key=lambda item: (item["start_char"], item["end_char"]))
    return found


def annotate(text: str, entities: Sequence[dict]) -> str:
    """The original text with every entity marked in place.

    ``[Harare](LOCATION)`` — the same shape as a Markdown link, so it survives
    a report, a CSV and a glance. Written back to front so that each insertion
    cannot move the offsets of the ones not yet done.
    """
    annotated = text
    for entity in sorted(entities, key=lambda item: item["start_char"], reverse=True):
        start, end = entity["start_char"], entity["end_char"]
        annotated = (
            f"{annotated[:start]}[{annotated[start:end]}]"
            f"({entity['entity_type']}){annotated[end:]}"
        )
    return annotated


def read_documents(texts: Sequence[str], form_data: dict) -> Tuple[List[List[dict]], dict]:
    """Run the pipeline over every row. Returns the entities per row and what
    the run was, so the panel can report which model actually answered."""
    model_name = resolve_spacy_model(form_data)
    keep = resolve_entity_types(form_data)
    patterns = resolve_extra_entities(form_data)
    use_spacy_labels = _as_bool(form_data.get("use_spacy_labels"), False)
    case_sensitive = _as_bool(form_data.get("case_sensitive"), DEFAULT_CASE_SENSITIVE)

    nlp = load_spacy_model(model_name)
    matcher = build_phrase_matcher(nlp, patterns, case_sensitive)
    disable = [name for name in nlp.pipe_names if name not in _KEEP_PIPES]

    cleaned = [
        (text if isinstance(text, str) else "")[:MAX_TEXT_CHARS] for text in texts
    ]

    per_row: List[List[dict]] = []
    for doc in nlp.pipe(cleaned, batch_size=NER_BATCH_SIZE, disable=disable):
        per_row.append(entities_in(doc, matcher, keep, use_spacy_labels))

    meta = {
        "model": model_name,
        "types_kept": list(keep),
        "custom_patterns": len(patterns),
        "labels": "spacy" if use_spacy_labels else "canonical",
    }
    return per_row, meta


# --------------------------------------------------------------------------- #
# The three output shapes
# --------------------------------------------------------------------------- #

def _entity_rows(
    df: pd.DataFrame, per_row: List[List[dict]], keep_empty: bool,
) -> pd.DataFrame:
    """One row per entity, carrying the whole source row with it."""
    records: List[dict] = []
    for position, entities in enumerate(per_row):
        source = df.iloc[position].to_dict()
        if not entities:
            if keep_empty:
                records.append({
                    **source,
                    "entity": "", "entity_type": "",
                    "start_char": -1, "end_char": -1,
                })
            continue
        for entity in entities:
            records.append({
                **source,
                "entity": entity["entity"],
                "entity_type": entity["entity_type"],
                "start_char": entity["start_char"],
                "end_char": entity["end_char"],
            })

    if not records:
        # Same columns, no rows — a downstream node should see an empty table
        # of the right shape rather than a table with no columns at all.
        return pd.DataFrame(
            columns=list(df.columns) + ["entity", "entity_type", "start_char", "end_char"],
        )
    return pd.DataFrame(records)


def _entity_columns(
    df: pd.DataFrame, per_row: List[List[dict]], prefix: str,
) -> pd.DataFrame:
    """The input table plus one column per type found. Row count unchanged."""
    out = df.copy()
    types: List[str] = []
    for entities in per_row:
        for entity in entities:
            if entity["entity_type"] not in types:
                types.append(entity["entity_type"])

    for entity_type in sorted(types):
        column = f"{prefix}{entity_type.lower()}"
        out[column] = [
            VALUE_SEPARATOR.join(
                dict.fromkeys(  # first occurrence order, no repeats
                    entity["entity"] for entity in entities
                    if entity["entity_type"] == entity_type
                )
            )
            for entities in per_row
        ]

    out[COUNT_COLUMN] = [len(entities) for entities in per_row]
    return out


def _annotated_column(
    df: pd.DataFrame, per_row: List[List[dict]], text_column: str, output_column: str,
) -> pd.DataFrame:
    out = df.copy()
    out[output_column] = [
        annotate(
            text if isinstance(text, str) else "",
            per_row[position],
        )
        for position, text in enumerate(df[text_column])
    ]
    out[COUNT_COLUMN] = [len(entities) for entities in per_row]
    return out


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

def apply_ner(df: pd.DataFrame, form_data: dict) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Find the entities and lay them out. Returns the frame and stats.

    Pure apart from loading the spaCy pipeline, so a Save Code export runs this
    exact function rather than a paraphrase of it.
    """
    output_mode = resolve_output_mode(form_data)

    # Checked before the column is resolved: an empty frame's columns come back
    # as float64 whatever they were meant to hold, so resolving first reports
    # "no text column" for a table whose real problem is that it is empty.
    if len(df) == 0:
        raise NERError("There is nothing to read — the input table is empty.")

    text_column = resolve_text_column(df, form_data)
    keep_empty = _as_bool(form_data.get("keep_rows_without_entities"), False)
    prefix = str(form_data.get("column_prefix") or DEFAULT_COLUMN_PREFIX)
    annotated_column = str(
        form_data.get("output_column") or DEFAULT_ANNOTATED_COLUMN
    )

    per_row, meta = read_documents(list(df[text_column]), form_data)

    if output_mode == "entities":
        out = _entity_rows(df, per_row, keep_empty)
    elif output_mode == "columns":
        out = _entity_columns(df, per_row, prefix)
    else:
        out = _annotated_column(df, per_row, text_column, annotated_column)
    out = out.reset_index(drop=True)

    flat = [entity for entities in per_row for entity in entities]
    type_counts = Counter(entity["entity_type"] for entity in flat)
    with_entities = sum(1 for entities in per_row if entities)

    stats: Dict[str, Any] = {
        **meta,
        "text_column": text_column,
        "output_mode": output_mode,
        "rows": int(len(df)),
        "output_rows": int(len(out)),
        "entities_found": len(flat),
        "unique_entities": len({
            (entity["entity"].lower(), entity["entity_type"]) for entity in flat
        }),
        "rows_with_entities": with_entities,
        "rows_without_entities": int(len(df)) - with_entities,
        "custom_matches": sum(
            1 for entity in flat if entity.get("source") == "custom"
        ),
        "type_counts": dict(type_counts.most_common()),
    }
    if output_mode == "columns":
        stats["column_prefix"] = prefix
    if output_mode == "annotated":
        stats["output_column"] = annotated_column

    counted = Counter(
        (entity["entity"], entity["entity_type"]) for entity in flat
    )
    stats["top_entities"] = [
        {"entity": entity, "type": entity_type, "count": count}
        for (entity, entity_type), count in counted.most_common(TOP_ENTITY_COUNT)
    ]
    # One or two rows shown with their entities marked, whatever the output
    # shape — reading the annotation is how you tell a good run from a bad one
    # far faster than reading a type tally.
    stats["samples"] = [
        {
            "text": annotate(
                str(df[text_column].iloc[position])[:SAMPLE_TEXT_CHARS],
                [
                    entity for entity in per_row[position]
                    if entity["end_char"] <= SAMPLE_TEXT_CHARS
                ],
            ),
            "entities": [
                {"entity": entity["entity"], "type": entity["entity_type"]}
                for entity in per_row[position]
            ],
        }
        for position in range(len(df))
        if per_row[position]
    ][:SAMPLE_ROW_COUNT]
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
        raise NERError("No input data. Run the parent node first.")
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


def init_ner_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer
    real column names before the node has run."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except NERError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_parquet_response(df, node_item.formData, out_doc)
    response["text_columns_available"] = text_like_columns(df)
    return response


def ner(form_data: dict) -> dict:
    """Dispatcher entry (original_id: ner)."""
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise NERError(
                "No input data. Connect this node to the text you want to read."
            )

        df = _read_parent_frame(node_item)
        df_out, stats = apply_ner(df, form_data)
        out_doc = persist_node_parquet(node_item, df_out)

        result = _node_parquet_response(df_out, form_data, out_doc)
        result["ner_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        return result
    except NodeItem.DoesNotExist:
        raise NERError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise NERError("Parquet document for input data does not exist.")
    except NERError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
