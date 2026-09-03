"""
Walk a workflow into a ReportModel: what the report is about, before anything
is laid out on a page.

Everything here is pure reading — graph rows, saved formData, saved
response_data, and the parquet each node published. No network, no rendering.
That keeps the interesting decisions (which tables are worth printing, how a
step is described in English) testable without producing a PDF.

Scope. A Report's own ancestry can never contain a chart: chart nodes declare
no outputs and are always leaves, so nothing can be wired from one. Reporting
on "everything upstream of me" would therefore produce a report with no charts
in it, which is not what anyone means by a report. The default scope is the
whole workflow; ``upstream`` narrows to this node's ancestry PLUS the charts
hanging off those ancestors, which is the useful reading for a canvas holding
two independent pipelines and two Report nodes.

(The Report node itself is not a leaf — it emits the generated document to a
delivery node such as Send Mail — but that is downstream of it and so is never
part of its own scope either way.)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: Nodes that originate data. Their configuration is the report's provenance.
SOURCE_TYPES = frozenset(
    {"read_csv", "read_json", "read_excel", "read_sql", "get_api", "api", "text_loader"}
)

CHART_TYPES = frozenset(
    {
        "bar_chart", "line_chart", "scatter_plot", "pie_chart",
        "heatmap", "time_series", "box_plot", "treemap",
    }
)

ML_TYPES = frozenset(
    {
        "split_data", "feature_select", "preprocess", "train",
        "evaluation", "predict", "feature_rank", "clustering",
    }
)

#: Never described as pipeline steps — they are canvas furniture or the
#: report itself, and listing them tells the reader nothing about the data.
META_TYPES = frozenset(
    {
        "save_code", "saveCode", "scheduler", "Scheduler",
        "ai_assistant", "aiAssistant", "report",
    }
)

DEFAULT_TABLE_MAX_ROWS = 15
MAX_TABLE_COLUMNS = 12


@dataclass
class ReportSource:
    """One origin of data — a file, a database table, or an endpoint."""

    node_name: str
    node_type: str
    kind: str
    detail: str
    rows: Optional[int] = None
    columns: Optional[int] = None


@dataclass
class ReportStep:
    """One processing step, in execution order, described in plain English."""

    index: int
    node_name: str
    node_type: str
    description: str
    rows: Optional[int] = None
    columns: Optional[int] = None
    status: str = "ok"


@dataclass
class ReportChart:
    node_name: str
    node_type: str
    title: str
    figure: Dict[str, Any]
    caption: str = ""


@dataclass
class ReportTable:
    node_name: str
    title: str
    columns: List[str]
    rows: List[List[str]]
    total_rows: int
    total_columns: int
    truncated_rows: bool = False
    truncated_columns: bool = False


@dataclass
class ReportMetrics:
    node_name: str
    heading: str
    items: List[tuple] = field(default_factory=list)


@dataclass
class ReportModel:
    title: str
    subtitle: str
    author: str
    workflow_name: str
    generated_at: datetime
    sources: List[ReportSource] = field(default_factory=list)
    steps: List[ReportStep] = field(default_factory=list)
    charts: List[ReportChart] = field(default_factory=list)
    tables: List[ReportTable] = field(default_factory=list)
    metrics: List[ReportMetrics] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    primary_dataset: Optional[ReportTable] = None
    node_count: int = 0

    @property
    def has_content(self) -> bool:
        return bool(self.sources or self.steps or self.charts or self.tables or self.metrics)


# --------------------------------------------------------------------------
# Describing a node in English
# --------------------------------------------------------------------------

def _fmt_list(values: Sequence[Any], *, limit: int = 4) -> str:
    items = [str(v) for v in values if str(v).strip()]
    if not items:
        return ""
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} (+{len(items) - limit} more)"


def _enabled_steps(pipeline: Any) -> List[str]:
    """Names of the enabled entries in a cleaning/schema pipeline."""
    if not isinstance(pipeline, list):
        return []
    names = []
    for entry in pipeline:
        if isinstance(entry, dict) and entry.get("enabled"):
            name = entry.get("step") or entry.get("op") or entry.get("type")
            if name:
                names.append(str(name).replace("_", " "))
    return names


def _describe_source(node_type: str, form_data: dict) -> str:
    if node_type == "read_sql":
        query = str(form_data.get("query") or "").strip()
        table = str(form_data.get("table") or "").strip()
        where = f'{form_data.get("db_type") or "database"} "{form_data.get("database") or ""}"'.strip()
        what = f'query on {where}' if query else f'table "{table}" in {where}'
        return f"Read from {what}"
    if node_type in ("get_api", "api"):
        return f'Fetched from {form_data.get("url") or "an HTTP endpoint"}'
    if node_type == "read_excel":
        sheet = form_data.get("sheet_name")
        return f'Read an Excel workbook{f" (sheet {sheet})" if sheet else ""}'
    if node_type == "text_loader":
        split_mode = str(form_data.get("split_mode") or "document")
        by = {
            "document": "as a single block",
            "page": "split by page",
            "paragraph": "split by paragraph",
            "chunk": f'split into {form_data.get("chunk_size") or 1000}-character chunks',
        }.get(split_mode, "as a single block")
        return f"Read a text document {by}"
    kind = {"read_csv": "CSV", "read_json": "JSON"}.get(node_type, "file")
    return f"Read a {kind} file"


def _describe_text_cleaner(form_data: dict) -> str:
    from node_editor.utils.text_ai.text_cleaner import TextCleanerError, resolve_operations

    try:
        operations = resolve_operations(form_data)
    except TextCleanerError:
        operations = []
    if not operations:
        return "Passed text through without cleaning it"
    readable = [name.replace("_", " ") for name in operations]
    return f"Cleaned text ({', '.join(readable)})"


def _describe_filter(form_data: dict) -> str:
    from node_editor.utils.data.filter import parse_filter_conditions

    conditions = parse_filter_conditions(form_data)
    if not conditions:
        return "Filtered rows (no conditions configured)"
    parts = []
    for condition in conditions[:3]:
        operator = str(condition.get("operator") or "equals").replace("_", " ")
        value = condition.get("value")
        parts.append(f'{condition.get("column")} {operator} {value}'.strip())
    extra = f" (+{len(conditions) - 3} more)" if len(conditions) > 3 else ""
    return f"Kept rows where {' and '.join(parts)}{extra}"


def _describe_aggregation(form_data: dict) -> str:
    if form_data.get("pivot_mode"):
        rows = _fmt_list(form_data.get("pivot_rows") or [])
        values = _fmt_list(form_data.get("pivot_values") or [])
        return f"Pivoted {values or 'values'} by {rows or 'the selected rows'}"
    rules = form_data.get("aggregation_rules") or []
    summary = []
    for rule in rules[:4]:
        if isinstance(rule, dict) and rule.get("column"):
            summary.append(f'{rule.get("operation") or "sum"} of {rule["column"]}')
    group_by = _fmt_list(form_data.get("group_by") or [])
    bucket = form_data.get("time_bucket")
    grouping = group_by or (f"{bucket} buckets" if bucket else "")
    if summary and grouping:
        return f"Summarised {_fmt_list(summary)} grouped by {grouping}"
    if summary:
        return f"Summarised {_fmt_list(summary)}"
    return "Aggregated the table"


def _describe_join(node_type: str, form_data: dict) -> str:
    keys = form_data.get("join_keys") or form_data.get("match_keys") or {}
    left = _fmt_list(keys.get("left") or []) if isinstance(keys, dict) else ""
    how = str(form_data.get("how") or "inner")
    if node_type == "fuzzy_join":
        threshold = form_data.get("matching_threshold", 80)
        return f"Fuzzy-matched two tables on {left or 'text keys'} at a {threshold}% similarity threshold"
    return f"Joined two tables ({how}) on {left or 'the configured keys'}"


def _describe_chart(node_type: str, form_data: dict) -> str:
    label = node_type.replace("_", " ")
    if node_type == "pie_chart":
        return f'Pie chart of {form_data.get("values_column") or "values"} by {form_data.get("labels_column") or "category"}'
    if node_type == "treemap":
        return f'Treemap of {form_data.get("values_column") or "values"} by {form_data.get("labels_column") or "category"}'
    if node_type == "box_plot":
        return f'Box plot of {_fmt_list(form_data.get("y_columns") or [])}'
    if node_type == "time_series":
        return f'Time series of {_fmt_list(form_data.get("y_columns") or [])} over {form_data.get("x_column") or "time"}'
    x = form_data.get("x_column")
    y = form_data.get("y_column")
    if x and y:
        return f"{label.capitalize()} of {y} against {x}"
    return f"Rendered a {label}"


def _describe_ml(node_type: str, form_data: dict, response_data: dict) -> str:
    if node_type == "split_data":
        test_size = form_data.get("test_size", 0.2)
        return f"Split the data into train and test sets ({test_size} held out)"
    if node_type == "feature_select":
        target = form_data.get("target_column")
        return f'Selected model features{f" for target {target}" if target else ""}'
    if node_type == "preprocess":
        return (
            f'Scaled numeric features with {form_data.get("numeric_scaler") or "the default scaler"} '
            f'and encoded categoricals with {form_data.get("categorical_encoder") or "the default encoder"}'
        )
    if node_type == "train":
        task = form_data.get("task_type") or "a model"
        target = form_data.get("target_column")
        return f'Trained a {task} model{f" to predict {target}" if target else ""}'
    if node_type == "evaluation":
        return "Scored the trained model on the held-out test set"
    if node_type == "predict":
        rows = (response_data.get("predict_config") or {}).get("n_rows_scored")
        return f'Scored {rows} new rows with the trained model' if rows else "Scored new rows with the trained model"
    if node_type == "feature_rank":
        return "Ranked features by their contribution to the model"
    if node_type == "clustering":
        algorithm = form_data.get("algorithm") or "k-means"
        return f"Grouped rows into clusters using {algorithm}"
    return node_type.replace("_", " ").capitalize()


def describe_node(node_type: str, form_data: Optional[dict], response_data: Optional[dict]) -> str:
    """
    One sentence saying what this node did to the data.

    This is what turns a list of node names into a methodology section a
    reader who has never seen the canvas can follow, so it reads the node's
    real configuration rather than echoing its type.
    """
    form_data = form_data if isinstance(form_data, dict) else {}
    response_data = response_data if isinstance(response_data, dict) else {}

    if node_type in SOURCE_TYPES:
        return _describe_source(node_type, form_data)
    if node_type == "filter":
        return _describe_filter(form_data)
    if node_type == "aggregation":
        return _describe_aggregation(form_data)
    if node_type in ("merge", "join", "join_merge", "fuzzy_join"):
        return _describe_join(node_type, form_data)
    if node_type == "cleaning":
        steps = _enabled_steps(form_data.get("cleaning_pipeline"))
        return f"Cleaned the data ({_fmt_list(steps)})" if steps else "Cleaning step (nothing enabled)"
    if node_type == "schema_editor":
        steps = _enabled_steps(form_data.get("schema_pipeline"))
        return f"Reshaped the schema ({_fmt_list(steps)})" if steps else "Schema step (nothing enabled)"
    if node_type in ("text_cleaner", "textCleaner", "clean_text"):
        return _describe_text_cleaner(form_data)
    if node_type in ("save_document", "saveDocument", "write_document"):
        fmt = str(form_data.get("format") or "txt").lower()
        name = str(form_data.get("file_name") or "").strip()
        called = f' as "{name}"' if name else ""
        return f"Saved the text as a {fmt.upper()} document{called}"
    if node_type in ("ner", "named_entity_recognition", "extract_entities"):
        shape = {
            "columns": "a column per entity type",
            "annotated": "the text marked up in place",
        }.get(str(form_data.get("output_mode") or "entities"), "one row per entity")
        return f"Found the named entities in the text ({shape})"
    if node_type in ("similarity_search", "similaritySearch", "search_similar"):
        query = str(form_data.get("query") or "").strip()
        metric = str(form_data.get("metric") or "cosine")
        where = f'"{query}"' if query else "a query"
        return f"Searched the text for rows similar to {where} ({metric} similarity)"
    if node_type in ("sentiment_analysis", "sentimentAnalysis", "sentiment"):
        scale = str(form_data.get("scale") or "three")
        points = "five-point" if scale == "five" else "three-point"
        return f"Scored the text for sentiment on a {points} scale"
    if node_type in ("text_classification", "textClassification", "classify_text"):
        labels = [
            str(entry.get("name") or entry) if isinstance(entry, (dict, str)) else ""
            for entry in (form_data.get("labels") or [])
        ]
        how = "keyword rules" if (form_data.get("method") or "keywords") == "keywords" \
            else "a classifier fitted on your examples"
        named = _fmt_list([label for label in labels if label])
        return f"Classified the text with {how} into {named or 'labels'}"
    if node_type in ("text_embedding", "textEmbedding", "embed_text"):
        provider = str(form_data.get("provider") or "spacy")
        how = (
            "local spaCy semantic embeddings" if provider == "spacy"
            else "local TF-IDF vectors (lexical, not semantic)"
        )
        dimensions = form_data.get("dimensions") or 300
        return f"Turned the text into {dimensions}-dimension {how}"
    if node_type in ("tokenizer", "tokenize", "Tokenizer"):
        mode = str(form_data.get("mode") or "word")
        unit = {
            "word": "words", "sentence": "sentences",
            "subword": "subwords (byte-pair encoding)", "character": "characters",
        }.get(mode, "words")
        return f"Split the text into {unit}"
    if node_type == "flatten":
        return f'Flattened nested columns {_fmt_list(form_data.get("nested_columns") or [])}'
    if node_type == "inspect":
        return "Profiled the table"
    if node_type in CHART_TYPES:
        return _describe_chart(node_type, form_data)
    if node_type in ML_TYPES:
        return _describe_ml(node_type, form_data, response_data)
    if node_type == "python_code":
        return "Ran a custom Python transformation"
    if node_type == "rest_api":
        return f'Sent the table to {form_data.get("url") or "an HTTP endpoint"} ({form_data.get("method") or "POST"})'
    if node_type == "write_sql":
        return f'Wrote the table to "{form_data.get("table") or "a database table"}" ({form_data.get("if_exists") or "append"})'
    if node_type == "save_file":
        return f'Exported the table as {str(form_data.get("format") or "a file").upper()}'
    if node_type in ("send_mail", "SendMail"):
        # Recipient addresses are deliberately counted, not listed: a report is
        # a shareable document, and printing who it was emailed to inside it
        # discloses a distribution list to everyone who later receives it.
        from node_editor.utils.mail.smtp import parse_recipients

        count = len(parse_recipients(form_data.get("to"))) + len(
            parse_recipients(form_data.get("cc"))
        )
        return f'Emailed the output to {count} recipient(s)' if count else "Email delivery step"
    if node_type == "condition_router":
        return f'Branched on {form_data.get("column")} {form_data.get("operator") or ">="} {form_data.get("threshold")}'
    return node_type.replace("_", " ").capitalize()


# --------------------------------------------------------------------------
# Reading node artifacts
# --------------------------------------------------------------------------

def _stats_of(response_data: dict) -> tuple:
    stats = response_data.get("stats") if isinstance(response_data, dict) else None
    if not isinstance(stats, dict):
        return None, None
    return stats.get("rows"), stats.get("columns")


def _format_cell(value: Any) -> str:
    import pandas as pd

    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float):
        return f"{value:,.4g}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    text = str(value)
    return text if len(text) <= 60 else f"{text[:57]}…"


def _table_from_parquet(
    parquet_file_id: Any,
    *,
    node_name: str,
    title: str,
    max_rows: int,
) -> Optional[ReportTable]:
    """A preview table read from a node's published parquet, or None."""
    import pandas as pd
    from wagtail.documents.models import Document

    if parquet_file_id is None:
        return None
    try:
        document = Document.objects.get(id=parquet_file_id)
        with document.file.open(mode="rb") as handle:
            df = pd.read_parquet(handle)
    except Exception:
        logger.exception("Report could not read parquet %s", parquet_file_id)
        return None

    total_rows = len(df)
    total_columns = len(df.columns)
    # A page is only so wide: past a dozen columns the cells shrink to
    # unreadable slivers, so the table is clipped and the omission stated.
    columns = list(df.columns[:MAX_TABLE_COLUMNS])
    preview = df.head(max_rows)

    return ReportTable(
        node_name=node_name,
        title=title,
        columns=[str(c) for c in columns],
        rows=[[_format_cell(row[c]) for c in columns] for _, row in preview.iterrows()],
        total_rows=total_rows,
        total_columns=total_columns,
        truncated_rows=total_rows > max_rows,
        truncated_columns=total_columns > MAX_TABLE_COLUMNS,
    )


def _figures_of(response_data: dict) -> List[tuple]:
    """(name, figure) pairs on a node — evaluation publishes several."""
    figures: List[tuple] = []
    named = response_data.get("plotly_figures")
    if isinstance(named, dict):
        for name, figure in named.items():
            if isinstance(figure, dict) and figure.get("data"):
                figures.append((str(name).replace("_", " ").title(), figure))
    if figures:
        return figures
    primary = response_data.get("plotly_figure") or response_data.get("figure")
    if isinstance(primary, dict) and primary.get("data"):
        figures.append(("", primary))
    return figures


def _metric_items(metrics: dict) -> List[tuple]:
    items: List[tuple] = []
    for key, value in metrics.items():
        if isinstance(value, (dict, list)):
            continue
        label = str(key).replace("_", " ").title()
        if isinstance(value, float):
            items.append((label, f"{value:,.4f}"))
        elif isinstance(value, int):
            items.append((label, f"{value:,}"))
        elif value is not None:
            items.append((label, str(value)))
    return items


# --------------------------------------------------------------------------
# Assembling the model
# --------------------------------------------------------------------------

def _in_scope_ids(graph: dict, report_html_id: str, scope: str) -> set:
    from node_editor.run_workflow.graph import ancestors_of

    all_ids = {n["id"] for n in graph.get("nodes", [])}
    if scope != "upstream":
        return all_ids

    upstream = ancestors_of(graph, report_html_id)
    # Charts are leaves, so none of them is ever an ancestor. Pull in the ones
    # that branch off a node already in scope — without this, "upstream" means
    # a report with no charts in it.
    types = {n["id"]: n.get("type") for n in graph.get("nodes", [])}
    for edge in graph.get("edges", []):
        source, target = edge.get("source"), edge.get("target")
        if source in upstream and types.get(target) in CHART_TYPES:
            upstream.add(target)
    return upstream


def _is_result_node(html_id: str, node_type: str, graph: dict) -> bool:
    """
    True for a table worth printing: a data node nothing else consumes.

    Intermediate frames (the output of a Filter that then feeds an
    Aggregation) are steps, not results — printing all of them buries the
    answer under its own working. A node with no data-consuming child is
    where the pipeline actually ended up.
    """
    if node_type in CHART_TYPES or node_type in META_TYPES:
        return False
    children = [
        e.get("target") for e in graph.get("edges", []) if e.get("source") == html_id
    ]
    types = {n["id"]: n.get("type") for n in graph.get("nodes", [])}
    return not any(types.get(child) not in CHART_TYPES for child in children if child)


def collect_report_model(
    workflow,
    report_node_item,
    form_data: Optional[dict] = None,
) -> ReportModel:
    """
    Build the ReportModel for one Report node from the saved workflow state.

    Reads only what the nodes already published, so it is exactly as current
    as the last time each node ran — which is why the Report node is deferred
    to the end of a workflow run (see run_workflow.constants.RUN_LAST_IDS).
    """
    from node_editor.models import NodeItem
    from node_editor.run_workflow.graph import build_graph_payload, execution_order

    form_data = form_data if isinstance(form_data, dict) else {}
    graph = build_graph_payload(workflow)
    scope = str(form_data.get("scope") or "workflow").strip().lower()
    in_scope = _in_scope_ids(graph, report_node_item.html_id, scope)
    order = [nid for nid in execution_order(graph) if nid in in_scope]

    items = {
        n.html_id: n
        for n in NodeItem.objects.filter(workflow=workflow).select_related("parent")
    }
    max_rows = _resolve_table_max_rows(form_data)
    include_all_tables = bool(form_data.get("include_all_tables"))

    model = ReportModel(
        title=_resolve_title(form_data, workflow),
        subtitle=str(form_data.get("subtitle") or "").strip(),
        author=str(form_data.get("author") or "").strip(),
        workflow_name=str(getattr(workflow, "name", "") or ""),
        generated_at=datetime.now(timezone.utc),
    )

    step_index = 0
    for html_id in order:
        node_item = items.get(html_id)
        if node_item is None or html_id == report_node_item.html_id:
            continue
        node_type = str(node_item.original_id or "")
        if node_type in META_TYPES:
            continue

        node_form = node_item.formData if isinstance(node_item.formData, dict) else {}
        response = node_item.response_data if isinstance(node_item.response_data, dict) else {}
        rows, columns = _stats_of(response)
        model.node_count += 1

        if response.get("pipeline_status") == "error" or response.get("error"):
            detail = response.get("error") or response.get("message") or "failed"
            model.warnings.append(f"{node_item.name}: {detail}")

        if node_type in SOURCE_TYPES:
            model.sources.append(
                ReportSource(
                    node_name=node_item.name,
                    node_type=node_type,
                    kind=node_type.replace("_", " ").title(),
                    detail=describe_node(node_type, node_form, response),
                    rows=rows,
                    columns=columns,
                )
            )

        step_index += 1
        model.steps.append(
            ReportStep(
                index=step_index,
                node_name=node_item.name,
                node_type=node_type,
                description=describe_node(node_type, node_form, response),
                rows=rows,
                columns=columns,
                status="error" if response.get("pipeline_status") == "error" else "ok",
            )
        )

        if node_type in CHART_TYPES or node_type == "evaluation" or node_type == "feature_rank":
            for name, figure in _figures_of(response):
                model.charts.append(
                    ReportChart(
                        node_name=node_item.name,
                        node_type=node_type,
                        title=f"{node_item.name}{f' — {name}' if name else ''}",
                        figure=figure,
                        caption=describe_node(node_type, node_form, response),
                    )
                )

        metrics = response.get("metrics")
        if isinstance(metrics, dict) and metrics:
            items_list = _metric_items(metrics)
            if items_list:
                model.metrics.append(
                    ReportMetrics(
                        node_name=node_item.name,
                        heading=f"{node_item.name} — model performance",
                        items=items_list,
                    )
                )

        wants_table = include_all_tables or _is_result_node(html_id, node_type, graph)
        if wants_table and node_type not in CHART_TYPES:
            table = _table_from_parquet(
                response.get("parquet_file_id"),
                node_name=node_item.name,
                title=node_item.name,
                max_rows=max_rows,
            )
            if table is not None:
                model.tables.append(table)

    model.primary_dataset = _primary_dataset(report_node_item, max_rows)
    return model


def _primary_dataset(report_node_item, max_rows: int) -> Optional[ReportTable]:
    """The table wired into the Report node itself — the report's subject."""
    parent = getattr(report_node_item, "parent", None)
    if parent is None:
        return None
    response = parent.response_data if isinstance(parent.response_data, dict) else {}
    return _table_from_parquet(
        response.get("parquet_file_id"),
        node_name=parent.name,
        title=parent.name,
        max_rows=max_rows,
    )


def _resolve_title(form_data: dict, workflow) -> str:
    title = str(form_data.get("title") or "").strip()
    if title:
        return title
    name = str(getattr(workflow, "name", "") or "").strip()
    return f"{name} Report" if name else "Workflow Report"


def _resolve_table_max_rows(form_data: dict) -> int:
    # `or DEFAULT` would be wrong here: 0 is a value the user set (via a number
    # input that allows it), not an absent one, and it should clamp to 1 rather
    # than silently become 15.
    raw = form_data.get("table_max_rows")
    if raw is None or raw == "":
        return DEFAULT_TABLE_MAX_ROWS
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_TABLE_MAX_ROWS
    return max(1, min(value, 100))
