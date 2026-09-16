"""
Generate plain, readable Python / Jupyter from a workflow export IR.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from node_editor.save_code.constants import (
    CHART_TYPES,
    GO_CHART_TYPES as _GO_CHART_TYPES,
    PX_CHART_TYPES as _PX_CHART_TYPES,
    normalize_type,
)
from node_editor.save_code.emitters import emit_plan

# typing names an embedded helper block may annotate with — imported only
# when the rendered code actually mentions one (see _import_specs).
_TYPING_NAMES = ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")


def requirements_for_types(node_types: Sequence[str]) -> List[str]:
    types = {normalize_type(t) for t in node_types}
    req = {"pandas>=2.0.0", "numpy>=1.24.0"}
    if {"read_excel", "save_file", "send_mail"} & types:
        req.add("openpyxl>=3.1.0")
    if {"read_csv", "save_file", "python_code"} & types:
        req.add("pyarrow>=12.0.0")
    if {"rest_api", "get_api"} & types:
        req.add("requests>=2.31.0")
    if {"read_sql", "write_sql"} & types:
        req.add("sqlalchemy>=2.0.0")
        req.add("psycopg2-binary>=2.9.0")
        req.add("pymysql>=1.1.0")
    if types & {
        "bar_chart", "line_chart", "scatter_plot", "pie_chart", "heatmap",
        "time_series", "box_plot", "treemap", "feature_rank", "evaluation", "clustering",
    }:
        req.add("plotly>=5.18.0")
    if types & {"split_data", "preprocess", "train", "evaluation", "predict", "clustering", "feature_rank"}:
        req.add("scikit-learn>=1.3.0")
    if types & {"train", "predict", "evaluation", "feature_rank"}:
        req.add("lightgbm>=4.0.0")
    if "fuzzy_join" in types:
        req.add("rapidfuzz>=3.0.0")
    if "report" in types:
        # The emitted report step writes the document itself; which library it
        # needs depends on the format that node was configured with, and the
        # type list alone doesn't carry that — so both are listed.
        req.add("reportlab>=4.0.0")
        req.add("python-docx>=1.1.0")
    if "aggregation" in types:
        req.add("numexpr>=2.8.0")
    if "save_document" in types:
        # Only the format the node was configured with is actually written,
        # but both renderers travel with the export: changing "format" in the
        # emitted config is the obvious edit, and it should not also need a
        # pip install to be worked out from a traceback.
        req.add("reportlab>=4.0.0")
        req.add("python-docx>=1.1.0")
    if "ner" in types:
        # The entity recogniser is the model, so the model is the dependency.
        req.add("spacy>=3.7.0")
        req.add(
            "en_core_web_md @ https://github.com/explosion/spacy-models/releases/"
            "download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl"
        )
    if "similarity_search" in types:
        # Embeds the query with Text Embedding's spaCy path, so it needs the
        # same pipeline that node does.
        req.add("spacy>=3.7.0")
        req.add(
            "en_core_web_md @ https://github.com/explosion/spacy-models/releases/"
            "download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl"
        )
    if "sentiment_analysis" in types:
        # Needs a real pipeline, not the blank tokenizer: the lemmatizer and the
        # parser are what attach negation and intensifiers to the words they
        # modify. Named here so an offline run of the export fails at pip
        # install rather than at the node.
        req.add("spacy>=3.7.0")
        req.add(
            "en_core_web_md @ https://github.com/explosion/spacy-models/releases/"
            "download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl"
        )
    if "text_classification" in types:
        # Both, for the same reason report lists reportlab and python-docx:
        # which method the export needs depends on how that node was
        # configured, and the type list alone does not carry it. No model
        # download — the keyword matcher uses spaCy's blank English tokenizer.
        req.add("spacy>=3.7.0")
        req.add("scikit-learn>=1.3.0")
    if "text_embedding" in types:
        # Both, for the same reason report lists reportlab and python-docx:
        # which provider the export needs depends on how that node was
        # configured, and the type list alone does not carry it. Unlike the
        # keyword classifier's blank tokenizer, the spacy provider also needs a
        # model package — which is deliberately NOT listed here: this function
        # sees node types, not their settings, so it cannot know whether the
        # export wants en_core_web_md, _lg or a non-English pipeline, and
        # pinning the wrong 40MB download for every export (including tfidf-only
        # ones) would be worse than not pinning one. The embedded
        # load_spacy_model raises with the exact `python -m spacy download
        # <name>` command for the model actually configured, at the moment the
        # script needs it.
        req.add("scikit-learn>=1.3.0")
        req.add("spacy>=3.7.0")
    if "text_loader" in types:
        # Both, for the same reason report lists reportlab and python-docx:
        # which one the export needs depends on the file that node was pointed
        # at, and the type list alone doesn't carry the extension.
        req.add("pypdf>=6.0.0")
        req.add("python-docx>=1.1.0")
    return sorted(req)


def _helper_block_specs(plan: List[Dict[str, Any]]) -> List[Tuple[int, str]]:
    """
    Embedded verbatim-source blocks (see embedded_helpers.py), one per
    distinct helper key actually called by this plan, each paired with the
    index of the EARLIEST plan step that calls it.

    A block is emitted per-step (via step["helper_key"], set by
    emit_plan/_step_helper_key), not per-type: a filter/cleaning node with
    nothing configured, or a merge reducible to a plain df.merge() call,
    sets helper_key to None and so contributes nothing here — the whole
    point is not dragging in a block's ~150 lines of verbatim source (or
    the imports only its internals need) for a node that never calls it.

    For a modular type (aggregation, filter, cleaning, schema_editor), each
    step also
    carries a "helper_selector" — the specific step/op/comparison names IT
    uses. When the plan
    has two nodes of the same modular type with different active steps
    (e.g. one cleaning node just deduping, another just validating), the
    selectors are unioned so the one shared block covers everything either
    of them calls — a selector of None ("full block", used when a node's
    config couldn't be safely narrowed) always wins the union. The block
    then lands on the FIRST of those nodes, which is the earliest cell it
    has to exist by for every caller to find it already defined.
    """
    from node_editor.save_code.embedded_helpers import helper_blocks_for_types

    first_index: Dict[str, int] = {}
    selectors: Dict[str, Optional[Any]] = {}
    for i, step in enumerate(plan):
        key = step.get("helper_key")
        if not key:
            continue
        incoming = step.get("helper_selector")
        if key not in selectors:
            first_index[key] = i
            selectors[key] = incoming
        elif selectors[key] is not None and incoming is not None:
            selectors[key] = selectors[key] | incoming
        else:
            selectors[key] = None

    blocks = helper_blocks_for_types(selectors)
    # first_index preserves first-appearance order (dicts are insertion-ordered).
    return [(first_index[k], blocks[k]) for k in first_index if blocks.get(k)]


def _import_specs(
    plan: List[Dict[str, Any]],
    block_specs: Sequence[Tuple[int, str]],
) -> List[Tuple[int, str]]:
    """
    Every import actually needed by this specific plan and nothing else,
    each paired with the index of the earliest plan step that needs it.

    Two different gates are used deliberately:
      - json/requests/sqlalchemy/plotly/sklearn are referenced directly by a
        node's OWN emitted lines, so they're gated on that node TYPE being
        present at all (step["type"]).
      - typing/numpy/re/ast are referenced only from inside embedded helper
        bodies, and WHICH of them a block needs depends on which slice of
        that block got embedded. A schema_editor node that only sorts pulls
        in neither `ast` (used solely by the "calculate" op's expression
        parser) nor `re` (solely by "rank"/"calculate"), so gating on the
        node type — or even on the helper key — imports modules the script
        never touches. They're gated instead on the rendered text actually
        referencing the module, which is exact by construction: these are
        all module-qualified call sites (`np.`, `re.`, `ast.`) or bare
        typing names used in annotations.

    fuzzy_join's unicodedata/defaultdict/rapidfuzz stay keyed off its block
    being present: that block is all-or-nothing, and `process`/`utils` are
    too generic to match on text alone.
    """
    types: Dict[str, int] = {}
    for i, step in enumerate(plan):
        types.setdefault(step["type"], i)

    # A module/name may be referenced by an embedded block or by a node's own
    # emitted lines; the import has to land no later than the first of either.
    scan: List[Tuple[int, str]] = list(block_specs)
    scan += [(i, "\n".join(step["lines"])) for i, step in enumerate(plan)]

    def first_type(*names: str) -> Optional[int]:
        found = [types[n] for n in names if n in types]
        return min(found) if found else None

    def first_ref(pattern: str) -> Optional[int]:
        rx = re.compile(pattern)
        found = [i for i, text in scan if rx.search(text)]
        return min(found) if found else None

    specs: List[Tuple[int, str]] = [(0, "import pandas as pd")]

    # Real "from typing import ..." rather than "from __future__ import
    # annotations": the future-import is a compiler flag, not a namespace
    # binding, and isn't guaranteed to carry over between separately
    # executed notebook cells. A plain import always does.
    typing_used = {n: first_ref(rf"\b{n}\b") for n in _TYPING_NAMES}
    typing_used = {n: i for n, i in typing_used.items() if i is not None}
    if typing_used:
        names = ", ".join(n for n in _TYPING_NAMES if n in typing_used)
        specs.append((min(typing_used.values()), f"from typing import {names}"))

    for pattern, line in ((r"\bnp\.", "import numpy as np"),):
        i = first_ref(pattern)
        if i is not None:
            specs.append((i, line))

    i = first_type("read_json")
    if i is not None:
        specs.append((i, "import json"))
    i = first_type("rest_api", "get_api")
    if i is not None:
        specs.append((i, "import requests"))
    i = first_type("similarity_search")
    if i is not None:
        # json to read Text Embedding's stored vector column back in. numpy is
        # covered by the \bnp\. scan above, spacy stays lazily imported.
        specs.append((i, "import json"))
    i = first_type("save_document")
    if i is not None:
        # io for the in-memory buffers the two renderers build into. `re` is
        # covered by the re\. scan below, which the filename and paragraph
        # patterns trip, and reportlab/python-docx stay lazily imported inside
        # the renderer that needs them.
        specs.append((i, "import io"))
    i = first_type("ner")
    if i is not None:
        # Counter for the type tallies, os for the SPACY_NER_MODEL override.
        # `re` is covered by the \bre\. scan below, which the model-name
        # pattern trips, and spacy stays lazily imported inside
        # load_spacy_model and build_phrase_matcher.
        specs.append((i, "from collections import Counter"))
        specs.append((i, "import os"))
    i = first_type("sentiment_analysis")
    if i is not None:
        # math for the squash, Counter for the label tallies. spacy stays
        # lazily imported inside load_spacy_model, and `re` is covered by the
        # \bre\. scan below.
        specs.append((i, "import math"))
        specs.append((i, "from collections import Counter"))
    i = first_type("text_classification")
    if i is not None:
        # json for the multilabel columns, Counter for the label tallies.
        # spacy and sklearn stay lazily imported inside the two method
        # builders, so an export using one needs only that one installed.
        specs.append((i, "import json"))
        specs.append((i, "from collections import Counter"))
    i = first_type("text_embedding")
    if i is not None:
        # json for the serialised vectors, math for the finite check on the
        # similarity scores, os for the SPACY_EMBEDDING_MODEL override. numpy
        # is covered by the \bnp\. scan above and `re` by the \bre\. scan
        # below, which the model-name pattern trips. sklearn and spacy stay
        # lazily imported inside the provider functions, so an export using one
        # needs only that one installed.
        specs.append((i, "import json"))
        specs.append((i, "import math"))
        specs.append((i, "import os"))
    i = first_type("tokenizer")
    if i is not None:
        # json for the tokens column's serialised lists, Counter for the BPE
        # pair frequencies and the token tallies. `re` is covered by the
        # \bre\. scan below, which the embedded patterns trip.
        specs.append((i, "import json"))
        specs.append((i, "from collections import Counter"))
    i = first_type("text_cleaner")
    if i is not None:
        # The cleaner's whole surface is stdlib: html.unescape for entities and
        # unicodedata for NFKC/NFD and the punctuation category test. `re` is
        # covered by the \bre\. scan below, which the embedded patterns trip.
        specs.append((i, "import html"))
        specs.append((i, "import unicodedata"))
    i = first_type("text_loader")
    if i is not None:
        # os.path resolves the format from the file name and names the source
        # column; io.BytesIO is what the embedded PDF/Word extractors wrap the
        # file bytes in. pypdf and python-docx stay lazily imported inside
        # those two extractors, exactly as the live node has them, so a
        # plain-text export needs neither package installed to run.
        specs.append((i, "import io"))
        specs.append((i, "import os"))
    i = first_type("read_sql", "write_sql")
    if i is not None:
        specs.append((i, "from sqlalchemy import create_engine"))
        specs.append((i, "from sqlalchemy.engine import URL"))
    i = first_type("send_mail")
    if i is not None:
        # smtplib/EmailMessage are the export's stand-in for the node's Gmail
        # API transport (see the send_mail emitter); os is for the SMTP
        # credentials, which are read from the environment rather than emitted.
        specs.append((i, "import os"))
        specs.append((i, "import smtplib"))
        specs.append((i, "from email.message import EmailMessage"))
    for pattern, line in (
        (r"\bre\.", "import re"),
        (r"\bast\.", "import ast"),
        (r"\blgb\.", "import lightgbm as lgb"),
    ):
        i = first_ref(pattern)
        if i is not None:
            specs.append((i, line))
    i = first_ref(r"\bpreprocess_string\b")
    if i is not None:
        specs.append((i, "import unicodedata"))
        specs.append((i, "from collections import defaultdict"))
        specs.append((i, "from rapidfuzz import fuzz, process, utils"))
    i = first_ref(r"\brun_feature_schema\b")
    if i is not None:
        # feature_select's _json_safe guards against NaN/inf via math.
        specs.append((i, "import math"))
    i = first_ref(r"\brun_rest_api\b")
    if i is not None:
        # base64 for _basic_auth_header, urlparse for _validate_url, json for
        # the body round-trip and _coerce_dict/_coerce_list, time for the
        # elapsed-ms figure the node also reports.
        specs.append((i, "import base64"))
        specs.append((i, "import json"))
        specs.append((i, "import time"))
        specs.append((i, "from urllib.parse import urlparse"))
    i = first_ref(r"\brun_predict\b")
    if i is not None:
        # sklearn for the sklearn.__version__ in predict_config; lgb at def time
        # for the lgb.Booster annotations in lgb_inference / _predict_inference.
        specs.append((i, "import math"))
        specs.append((i, "import sklearn"))
        specs.append((i, "import lightgbm as lgb"))
    i = first_ref(r"\brun_evaluation\b")
    if i is not None:
        # `sklearn` is for the sklearn.__version__ recorded in eval_config;
        # `lgb` is needed at def time by the lgb.Booster annotations in
        # lgb_inference and _resolve_evaluation_class_labels.
        specs.append((i, "import math"))
        specs.append((i, "import sklearn"))
        specs.append((i, "import lightgbm as lgb"))
        specs.append((i, "from sklearn.metrics import accuracy_score, average_precision_score, "
                        "confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, "
                        "precision_score, precision_recall_curve, r2_score, recall_score, "
                        "roc_auc_score, roc_curve"))
    i = first_ref(r"\brun_feature_rank\b")
    if i is not None:
        # lgb is needed at def time too: _resolve_feature_names annotates its
        # first parameter as lgb.Booster.
        specs.append((i, "import math"))
        specs.append((i, "import lightgbm as lgb"))
    i = first_ref(r"\brun_train\b")
    if i is not None:
        # `lgb` is for lgb.__version__ and lgb.early_stopping; the estimator
        # classes are what _build_model instantiates.
        specs.append((i, "import math"))
        specs.append((i, "import lightgbm as lgb"))
        specs.append((i, "from lightgbm import LGBMClassifier, LGBMRegressor"))
    else:
        # A train step that writes its estimator out names the class it
        # constructs, so scan for that rather than for the entry point. `lgb`
        # itself is covered by the \blgb\. scan below, which the version
        # string and the early-stopping callback trip.
        estimators = [
            name for name in ("LGBMClassifier", "LGBMRegressor")
            if first_ref(rf"\b{name}\b") is not None
        ]
        if estimators:
            specs.append((
                min(first_ref(rf"\b{name}\b") for name in estimators),
                "from lightgbm import " + ", ".join(estimators),
            ))
    i = first_ref(r"\brun_fit_preprocess\b")
    if i is not None:
        # Keyed off the entry point: that block is all-or-nothing, and its
        # sklearn surface is wide enough that per-name scanning would only
        # obscure what it needs.
        specs.append((i, "import math"))
        specs.append((i, "import re"))
        specs.append((i, "from collections import defaultdict"))
        specs.append((i, "from functools import partial"))
        specs.append((i, "import sklearn"))
        specs.append((i, "from sklearn.base import BaseEstimator, TransformerMixin"))
        specs.append((i, "from sklearn.compose import ColumnTransformer"))
        specs.append((i, "from sklearn.feature_selection import SelectKBest, SelectPercentile, "
                        "VarianceThreshold, f_classif, f_regression, mutual_info_classif, "
                        "mutual_info_regression"))
        specs.append((i, "from sklearn.pipeline import Pipeline"))
        specs.append((i, "from sklearn.preprocessing import LabelEncoder, MinMaxScaler, "
                        "OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler"))
    else:
        # A preprocess step that writes its transformations out names exactly
        # the estimators it constructs, so here per-name scanning is the
        # precise answer rather than the obscuring one.
        for pattern, line in (
            (r"\bColumnTransformer\b", "from sklearn.compose import ColumnTransformer"),
            (r"\bPipeline\b", "from sklearn.pipeline import Pipeline"),
            (r"\bVarianceThreshold\b", "from sklearn.feature_selection import VarianceThreshold"),
            (r"\b(BaseEstimator|TransformerMixin)\b",
             "from sklearn.base import BaseEstimator, TransformerMixin"),
        ):
            j = first_ref(pattern)
            if j is not None:
                specs.append((j, line))
        estimators = [
            name for name in (
                "LabelEncoder", "MinMaxScaler", "OneHotEncoder",
                "OrdinalEncoder", "RobustScaler", "StandardScaler",
            )
            if first_ref(rf"\b{name}\b") is not None
        ]
        if estimators:
            specs.append((
                min(first_ref(rf"\b{name}\b") for name in estimators),
                "from sklearn.preprocessing import " + ", ".join(estimators),
            ))
    if first_ref(r"\brun_clustering\b") is None:
        # A clustering step that writes its estimator out names exactly what it
        # constructs; the block below keeps its own all-or-nothing import.
        estimators = [
            name for name in ("AgglomerativeClustering", "Birch", "DBSCAN", "KMeans")
            if first_ref(rf"\b{name}\b") is not None
        ]
        if estimators:
            specs.append((
                min(first_ref(rf"\b{name}\b") for name in estimators),
                "from sklearn.cluster import " + ", ".join(estimators),
            ))
        j = first_ref(r"\b(silhouette_score|davies_bouldin_score|calinski_harabasz_score)\b")
        if j is not None:
            specs.append((j, "from sklearn.metrics import calinski_harabasz_score, "
                             "davies_bouldin_score, silhouette_score"))
    i = first_ref(r"\brun_clustering\b")
    if i is not None:
        # The clustering block is all-or-nothing, so it's keyed off its entry
        # point rather than scanned name by name. `import sklearn` is for the
        # sklearn.__version__ that _cluster_config_from_form records, and
        # `math` for the NaN/inf checks in _json_safe.
        specs.append((i, "import math"))
        specs.append((i, "import sklearn"))
        specs.append((i, "from sklearn.cluster import AgglomerativeClustering, Birch, DBSCAN, KMeans"))
        specs.append((i, "from sklearn.metrics import calinski_harabasz_score, "
                        "davies_bouldin_score, silhouette_score"))
        specs.append((i, "from sklearn.preprocessing import StandardScaler"))
    i = first_type("split_data")
    if i is not None:
        # Needed whether or not the full run_split_data helper is embedded —
        # the no-stratification bypass calls train_test_split() directly.
        specs.append((i, "from sklearn.model_selection import train_test_split"))
    i = first_type(*_PX_CHART_TYPES)
    if i is not None:
        specs.append((i, "import plotly.express as px"))
    i = first_type(*_GO_CHART_TYPES)
    if i is not None:
        specs.append((i, "import plotly.graph_objects as go"))

    # Two blocks can want the same module (feature_select, preprocess and
    # clustering all need math), so keep one copy of each line, at the earliest
    # cell that needs it — a notebook cell can't rely on a later cell's import.
    #
    # This is why every spec above must be ONE complete statement on one line:
    # a parenthesised multi-line import would be several specs, and deduping
    # them independently drops the shared closing paren the moment a second
    # group appears, leaving "import (" unterminated.
    for _, line in specs:
        assert not line.startswith((" ", ")")), f"import spec is not a whole statement: {line!r}"
    earliest: Dict[str, int] = {}
    for idx, line in specs:
        if line not in earliest or idx < earliest[line]:
            earliest[line] = idx
    return [(earliest[line], line) for line in dict.fromkeys(line for _, line in specs)]


def _ends_on_a_chart(plan: List[Dict[str, Any]]) -> bool:
    """
    True when the last step is a chart node, whose emitted lines already
    close with `{stem}_fig.show()`.

    A chart doesn't transform anything — its out_var is the input frame
    passed straight through — so the usual trailing preview would re-print
    the previous node's dataframe *after* the figure, as if the chart were
    an intermediate step. The figure is the output; the export ends there.
    """
    return bool(plan) and plan[-1]["type"] in CHART_TYPES


def build_generated_python(ir: Dict[str, Any], plan: Optional[List[Dict[str, Any]]] = None) -> str:
    if plan is None:
        plan = emit_plan(ir)

    block_specs = _helper_block_specs(plan)

    # A .py script reads top-down, so it keeps the conventional shape:
    # every import at the top, then the helper definitions, then the body.
    lines: List[str] = []
    lines.extend(line for _, line in _import_specs(plan, block_specs))
    lines.append("")

    for _, block in block_specs:
        lines.append(block)
        lines.append("")

    for step in plan:
        step_lines = list(step["lines"])
        if len(plan) == 1 and step_lines and step_lines[0].startswith("# "):
            step_lines = step_lines[1:]
        lines.extend(step_lines)
        lines.append("")

    if plan and not _ends_on_a_chart(plan):
        final_var = plan[-1].get("out_var", "df")
        lines.extend([
            f"print({final_var}.head())",
            "",
        ])

    return "\n".join(lines).rstrip() + "\n"


def _code_cell(lines: List[str]) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines] if lines else [],
    }


def build_notebook(ir: Dict[str, Any], plan: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    One cell per node_item (matching how the workflow itself is laid out) —
    but no separate "setup" cells. Imports and embedded helper functions are
    prepended to the cell of the node that needs them (there's nothing
    useful to look at in an imports-only cell before any real code runs),
    and the final dataframe preview is appended to the LAST node's own cell
    as a bare `{var}.head()` expression — Jupyter renders a trailing
    expression as a rich HTML table, which `print(...)` would just flatten
    to plain text, so no separate print-only cell either. A chart-final
    workflow gets no preview at all: the figure IS the output (see
    _ends_on_a_chart).

    Setup lands on the node that needs it, not all on cell 1: a schema-editor
    node three cells down is the only thing calling execute_schema_editor,
    so its ~150 lines of embedded source belong in ITS cell, next to the
    call, rather than burying that cell-1 read_csv under machinery it has
    nothing to do with. Cells still run top-down, so a definition placed on
    the first node that calls it is always in scope for later ones too.

    The one exception is a python_code node: whatever import statements the
    user's own pasted code contains stay exactly where the user put them,
    inline in that node's cell — we never rewrite user code.
    """
    if plan is None:
        plan = emit_plan(ir)

    cells: List[Dict[str, Any]] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# {ir['workflow_name']}\n",
                "Readable code export from Ruzivoflow.\n",
            ],
        },
    ]

    if not plan:
        return _notebook_payload(ir, cells)

    block_specs = _helper_block_specs(plan)
    imports_by_cell: Dict[int, List[str]] = {}
    for idx, line in _import_specs(plan, block_specs):
        imports_by_cell.setdefault(idx, []).append(line)
    blocks_by_cell: Dict[int, List[str]] = {}
    for idx, block in block_specs:
        blocks_by_cell.setdefault(idx, []).append(block)

    last_index = len(plan) - 1
    ends_on_chart = _ends_on_a_chart(plan)
    for idx, step in enumerate(plan):
        setup_lines: List[str] = list(imports_by_cell.get(idx, []))
        for block in blocks_by_cell.get(idx, []):
            if setup_lines:
                setup_lines.append("")
                setup_lines.append("")
            setup_lines.extend(block.split("\n"))

        cell_lines = list(step["lines"])
        if setup_lines:
            cell_lines = setup_lines + [""] + cell_lines
        if idx == last_index and not ends_on_chart:
            cell_lines = cell_lines + ["", f"{step.get('out_var', 'df')}.head()"]
        cells.append(_code_cell(cell_lines))

    return _notebook_payload(ir, cells)


def _notebook_payload(ir: Dict[str, Any], cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
            "ruzivoflow": {
                "schema_version": 3,
                "workflow_id": ir["workflow_id"],
                "workflow_name": ir["workflow_name"],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
