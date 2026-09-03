"""
Text Classification node — assign categories to text, standalone.

No language-model API. Two methods, both running entirely on this server:

``keywords``  You name each label and the words that signal it. spaCy's
              PhraseMatcher does the matching, so "log in" matches as a phrase,
              "Log In" matches case-insensitively, and punctuation next to a
              word does not hide it. Deterministic and instantly explainable —
              the panel can show you exactly which words fired.

``examples``  You give each label a handful of example texts. The node fits a
              TF-IDF + logistic-regression classifier on them at run time and
              applies it to every row. Few-shot rather than zero-shot: it
              generalises past the exact words you listed, at the cost of
              needing three or four examples per label to be worth anything.

Both handle the three shapes: binary (exactly two labels), multiclass (one
label from many) and multilabel (any number, each scored independently).

Where this sits next to the ML nodes
------------------------------------
The output is an ordinary ``label`` column, which is exactly what Feature
Select and Train want as their ``target_column``. That is the intended
integration: use this node to label a dataset cheaply, then train a real
classifier on Text Embedding features from those labels.

For a *trained* classifier the existing chain already does the job — Text
Embedding → Split Data → Train → Evaluation → Predict — and Predict is the node
that applies a fitted model. This node deliberately does not duplicate it; it
covers the case where there is no training set yet, which is how most
classification work actually starts.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

METHODS = ("keywords", "examples")
DEFAULT_METHOD = "keywords"

CLASSIFICATION_TYPES = ("multiclass", "binary", "multilabel")
DEFAULT_CLASSIFICATION_TYPE = "multiclass"

DEFAULT_OUTPUT_COLUMN = "label"
DEFAULT_FALLBACK_LABEL = "unclassified"
DEFAULT_MULTILABEL_THRESHOLD = 0.5

#: Fewest examples per label the ``examples`` method will accept. One example
#: fits a classifier that has memorised one sentence; the warning has to come
#: before the run rather than after a confusing result.
MIN_EXAMPLES_PER_LABEL = 2

SAMPLE_TEXT_CHARS = 240


class TextClassificationError(ValueError):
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


def _string_list(raw: Any) -> List[str]:
    """A list of strings from a real list or a comma/newline-separated string."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in re.split(r"[,\n;]+", raw) if part.strip()]
    if isinstance(raw, (list, tuple, set)):
        return [str(part).strip() for part in raw if part is not None and str(part).strip()]
    return []


def resolve_method(form_data: dict) -> str:
    method = str(form_data.get("method") or DEFAULT_METHOD).strip().lower()
    if method not in METHODS:
        raise TextClassificationError(
            f'Unknown classification method "{method}". Available: {", ".join(METHODS)}.'
        )
    return method


def resolve_classification_type(form_data: dict) -> str:
    value = str(
        form_data.get("classification_type") or DEFAULT_CLASSIFICATION_TYPE
    ).strip().lower()
    if value not in CLASSIFICATION_TYPES:
        raise TextClassificationError(
            f'Unknown classification type "{value}". '
            f'Available: {", ".join(CLASSIFICATION_TYPES)}.'
        )
    return value


def resolve_threshold(form_data: dict) -> float:
    try:
        threshold = float(form_data.get("multilabel_threshold", DEFAULT_MULTILABEL_THRESHOLD))
    except (TypeError, ValueError):
        return DEFAULT_MULTILABEL_THRESHOLD
    return min(max(threshold, 0.0), 1.0)


def resolve_min_confidence(form_data: dict) -> float:
    try:
        value = float(form_data.get("min_confidence", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return min(max(value, 0.0), 1.0)


def resolve_labels(form_data: dict, method: str, classification_type: str) -> List[dict]:
    """Normalize the label list and check it can actually drive this method.

    Every failure here is one that would otherwise show up as a table of
    "unclassified" and leave the user guessing which of half a dozen things
    was wrong.
    """
    raw = form_data.get("labels")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise TextClassificationError(
            "Add at least two labels, each with a name and either keywords or examples."
        )

    labels: List[dict] = []
    seen = set()
    for entry in raw:
        if isinstance(entry, str):
            entry = {"name": entry}
        if not isinstance(entry, dict):
            raise TextClassificationError(
                "Each label must be an object with a name, or a plain label name."
            )
        name = str(entry.get("name") or "").strip()
        if not name:
            raise TextClassificationError("Every label needs a name.")
        if name in seen:
            raise TextClassificationError(f'Duplicate label "{name}".')
        seen.add(name)
        labels.append({
            "name": name,
            "description": str(entry.get("description") or "").strip(),
            "keywords": _string_list(entry.get("keywords")),
            "examples": _string_list(entry.get("examples")),
        })

    if len(labels) < 2:
        raise TextClassificationError(
            "Classification needs at least two labels to choose between."
        )

    if classification_type == "binary" and len(labels) != 2:
        raise TextClassificationError(
            f"Binary classification needs exactly two labels, but {len(labels)} were "
            f"given. Switch the type to multiclass, or remove the extra labels."
        )

    field = "keywords" if method == "keywords" else "examples"
    empty = [label["name"] for label in labels if not label[field]]
    if empty:
        raise TextClassificationError(
            f'These labels have no {field}: {", ".join(empty)}. '
            f"Every label needs at least one."
        )

    if method == "examples":
        thin = [
            f'{label["name"]} ({len(label["examples"])})'
            for label in labels
            if len(label["examples"]) < MIN_EXAMPLES_PER_LABEL
        ]
        if thin:
            raise TextClassificationError(
                f"The examples method needs at least {MIN_EXAMPLES_PER_LABEL} examples "
                f'per label. Too few for: {", ".join(thin)}.'
            )

    return labels


def text_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_text_column(df: pd.DataFrame, form_data: dict) -> str:
    """Which column to classify. Prefers one called "text", as Text Loader makes."""
    requested = form_data.get("text_column")
    if requested:
        if requested not in df.columns:
            raise TextClassificationError(
                f'Column "{requested}" is not in the input data. '
                f'Available: {", ".join(str(c) for c in df.columns)}.'
            )
        return str(requested)

    candidates = text_like_columns(df)
    if not candidates:
        raise TextClassificationError("The input data has no text column to classify.")
    return "text" if "text" in candidates else candidates[0]


# --------------------------------------------------------------------------- #
# Keyword method
# --------------------------------------------------------------------------- #

def build_keyword_matcher(labels: Sequence[dict]):
    """A spaCy PhraseMatcher over every label's keywords.

    spaCy's blank English pipeline is a tokenizer and nothing else — no model
    download, no network. It earns its place over a regex by tokenizing the way
    English actually works: "log in" matches as a phrase, a full stop against a
    word does not hide it, and attr="LOWER" makes it case-insensitive without
    lowercasing the user's text.
    """
    try:
        from spacy.lang.en import English
        from spacy.matcher import PhraseMatcher
    except ImportError as exc:  # pragma: no cover - depends on the deployment
        raise TextClassificationError(
            "The 'spacy' package is not installed on this server, so keyword "
            "classification is unavailable."
        ) from exc

    nlp = English()
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    for label in labels:
        patterns = [nlp.make_doc(keyword) for keyword in label["keywords"]]
        if patterns:
            matcher.add(label["name"], patterns)
    return nlp, matcher


def score_with_keywords(
    text: str, nlp, matcher, labels: Sequence[dict],
) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """Per-label score in 0..1, plus which keywords actually fired.

    The score is the share of that label's keywords found, so a label with one
    very specific keyword is not automatically beaten by a label with twenty
    vague ones.
    """
    scores = {label["name"]: 0.0 for label in labels}
    matched: Dict[str, List[str]] = {label["name"]: [] for label in labels}
    if not text.strip():
        return scores, matched

    doc = nlp(text)
    hits: Dict[str, set] = {label["name"]: set() for label in labels}
    for match_id, start, end in matcher(doc):
        name = nlp.vocab.strings[match_id]
        if name in hits:
            hits[name].add(doc[start:end].text.lower())

    for label in labels:
        name = label["name"]
        total = len(label["keywords"]) or 1
        scores[name] = len(hits[name]) / total
        matched[name] = sorted(hits[name])
    return scores, matched


# --------------------------------------------------------------------------- #
# Examples method
# --------------------------------------------------------------------------- #

def build_example_classifier(labels: Sequence[dict], classification_type: str):
    """Fit a TF-IDF + logistic-regression classifier on the label examples.

    Refitted on every run rather than persisted: the training set is the
    handful of examples in this node's own configuration, so fitting is
    milliseconds and a stored model would only be a way for the classifier to
    fall out of step with the examples the user is looking at.

    Word and character n-grams together, because the training set is tiny —
    character n-grams still find a signal in a label whose examples share a
    stem rather than a whole word.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import FeatureUnion, Pipeline

    texts: List[str] = []
    targets: List[str] = []
    for label in labels:
        for example in label["examples"]:
            texts.append(example)
            targets.append(label["name"])

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1,
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1,
        )),
    ])

    base = LogisticRegression(max_iter=1000, class_weight="balanced")
    if classification_type == "multilabel":
        # One independent yes/no per label, which is what multilabel means —
        # a softmax over labels could never return two of them at once.
        estimator = OneVsRestClassifier(base)
        y = np.array([[1 if t == label["name"] else 0 for label in labels] for t in targets])
    else:
        estimator = base
        y = np.array(targets)

    pipeline = Pipeline([("features", features), ("estimator", estimator)])
    pipeline.fit(texts, y)
    return pipeline, len(texts)


def score_with_examples(
    texts: Sequence[str], pipeline, labels: Sequence[dict], classification_type: str,
) -> List[Dict[str, float]]:
    """Per-row, per-label probability."""
    names = [label["name"] for label in labels]
    safe = [text if isinstance(text, str) and text.strip() else "" for text in texts]

    if classification_type == "multilabel":
        raw = pipeline.predict_proba(safe)
        matrix = np.asarray(raw, dtype=float)
        return [
            {name: float(row[index]) for index, name in enumerate(names)}
            for row in matrix
        ]

    probabilities = pipeline.predict_proba(safe)
    classes = list(pipeline.named_steps["estimator"].classes_)
    return [
        {name: float(row[classes.index(name)]) if name in classes else 0.0 for name in names}
        for row in probabilities
    ]


# --------------------------------------------------------------------------- #
# Assigning labels
# --------------------------------------------------------------------------- #

def assign_from_scores(
    scores: Dict[str, float],
    *,
    classification_type: str,
    threshold: float,
    min_confidence: float,
    fallback_label: str,
) -> Tuple[Any, float]:
    """Turn per-label scores into the assignment for one row."""
    if classification_type == "multilabel":
        chosen = sorted(
            (name for name, score in scores.items() if score >= threshold),
            key=lambda name: (-scores[name], name),
        )
        confidence = max(scores.values()) if scores else 0.0
        return chosen, confidence

    if not scores:
        return fallback_label, 0.0

    # Highest score wins, ties broken on the label name so the same input
    # always produces the same answer.
    name, score = min(scores.items(), key=lambda item: (-item[1], item[0]))

    # No signal at all means no answer. Picking the alphabetically first label
    # off a row of zeros would look like a classification and be noise.
    if score <= 0 or score < min_confidence:
        return fallback_label, float(score)
    return name, float(score)


def apply_text_classification(
    df: pd.DataFrame, form_data: dict,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Classify the chosen column. Returns the frame and its stats.

    Pure: no Document or NodeItem involved, so a Save Code export runs this
    exact function rather than a paraphrase of it.
    """
    method = resolve_method(form_data)
    classification_type = resolve_classification_type(form_data)
    labels = resolve_labels(form_data, method, classification_type)
    column = resolve_text_column(df, form_data)
    threshold = resolve_threshold(form_data)
    min_confidence = resolve_min_confidence(form_data)
    fallback_label = str(form_data.get("fallback_label") or DEFAULT_FALLBACK_LABEL)
    output_column = str(form_data.get("output_column") or DEFAULT_OUTPUT_COLUMN)
    include_confidence = _as_bool(form_data.get("include_confidence"), True)

    texts = [value if isinstance(value, str) else "" for value in df[column]]

    per_row_scores: List[Dict[str, float]] = []
    per_row_matches: List[Dict[str, List[str]]] = []
    training_size = 0

    if method == "keywords":
        nlp, matcher = build_keyword_matcher(labels)
        for text in texts:
            scores, matched = score_with_keywords(text, nlp, matcher, labels)
            per_row_scores.append(scores)
            per_row_matches.append(matched)
    else:
        pipeline, training_size = build_example_classifier(labels, classification_type)
        per_row_scores = score_with_examples(texts, pipeline, labels, classification_type)
        per_row_matches = [{} for _ in texts]

    assignments: List[Any] = []
    confidences: List[float] = []
    for scores in per_row_scores:
        assigned, confidence = assign_from_scores(
            scores,
            classification_type=classification_type,
            threshold=threshold,
            min_confidence=min_confidence,
            fallback_label=fallback_label,
        )
        assignments.append(assigned)
        confidences.append(confidence)

    out = df.copy()
    if classification_type == "multilabel":
        out[output_column] = [json.dumps(item, ensure_ascii=False) for item in assignments]
        out[f"{output_column}_scores"] = [
            json.dumps({k: round(v, 4) for k, v in scores.items()}, ensure_ascii=False)
            for scores in per_row_scores
        ]
        counts = Counter(name for item in assignments for name in item)
        unclassified = sum(1 for item in assignments if not item)
    else:
        out[output_column] = assignments
        counts = Counter(assignments)
        unclassified = counts.get(fallback_label, 0)

    if include_confidence:
        out[f"{output_column}_confidence"] = [round(value, 4) for value in confidences]

    stats: Dict[str, Any] = {
        "method": method,
        "classification_type": classification_type,
        "text_column": column,
        "output_column": output_column,
        "labels": [label["name"] for label in labels],
        "label_counts": {name: int(count) for name, count in sorted(counts.items())},
        "unclassified": int(unclassified),
        "rows": int(len(df)),
        "fallback_label": fallback_label,
    }
    if classification_type == "multilabel":
        stats["multilabel_threshold"] = threshold
    if method == "examples":
        stats["training_examples"] = training_size
    stats["sample"] = build_sample(
        texts, assignments, confidences, per_row_matches, column,
    )
    return out, stats


def build_sample(
    texts: Sequence[str],
    assignments: Sequence[Any],
    confidences: Sequence[float],
    matches: Sequence[Dict[str, List[str]]],
    column: str,
) -> Optional[dict]:
    """One classified row for the panel, from the first row with text.

    Includes which keywords fired, which is the difference between "it said
    Delivery" and "it said Delivery because it saw 'where is my order'".
    """
    for position, text in enumerate(texts):
        if not text.strip():
            continue
        assigned = assignments[position]
        matched = matches[position] if position < len(matches) else {}
        fired = sorted({
            keyword
            for name, keywords in (matched or {}).items()
            for keyword in keywords
        })
        return {
            "column": column,
            "text": text[:SAMPLE_TEXT_CHARS],
            "label": assigned,
            "confidence": round(float(confidences[position]), 4),
            "matched_keywords": fired,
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
        raise TextClassificationError("No input data. Run the parent node first.")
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


def init_text_classification_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer
    real column names before any labels have been defined."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except TextClassificationError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_parquet_response(df, node_item.formData, out_doc)
    response["text_columns_available"] = text_like_columns(df)
    return response


def text_classification(form_data: dict) -> dict:
    """Dispatcher entry (original_id: text_classification)."""
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise TextClassificationError(
                "No input data. Connect this node to a text source first."
            )

        df = _read_parent_frame(node_item)
        df_out, stats = apply_text_classification(df, form_data)
        out_doc = persist_node_parquet(node_item, df_out)

        result = _node_parquet_response(df_out, form_data, out_doc)
        result["classification_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        sample = stats.pop("sample", None)
        if sample is not None:
            result["sample"] = sample
        return result
    except NodeItem.DoesNotExist:
        raise TextClassificationError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise TextClassificationError("Parquet document for input data does not exist.")
    except TextClassificationError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
