"""
The prose in a report: executive summary, key findings, conclusion.

Gemini writes it when a key is configured and the node asks for it; otherwise
a deterministic writer produces the same three sections from the same facts.
The fallback is not a degraded placeholder — a report that says "13 rows from
orders.csv, grouped into 4 regions, charted twice" is genuinely useful, and
making it the floor means the node never fails just because an API key is
missing, a quota ran out, or the network is down.

The model is only ever asked to *interpret* facts that are already in the
ReportModel and are printed elsewhere in the same document. It is never the
source of a number: every figure it is given comes from the collected model,
so a reader can check any claim in the summary against the tables and charts
on the following pages.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

#: Cap on what is sent to the model. A report over a wide table with a long
#: pipeline can otherwise push a large prompt for no extra insight.
MAX_PROMPT_CHART_ROWS = 12
MAX_PROMPT_TABLE_ROWS = 8

SYSTEM_PROMPT = """You are a senior data analyst writing the prose sections of a
formal analytics report. You are given a structured description of a data
pipeline that has already run: its sources, the steps it applied, the charts it
produced (with the numbers behind them), result tables, and any model metrics.

Write three sections:

- "executive_summary": 2-4 sentences a business reader can act on. Lead with
  what the data shows, not with what the pipeline did.
- "findings": 3-6 short bullet strings. Each must cite a specific number,
  category or metric drawn from the supplied data. Compare and rank things
  (largest, smallest, share of total, change between groups). No bullet may
  restate the pipeline mechanics.
- "conclusion": 2-4 sentences. Say what the analysis supports, name the single
  clearest next action, and state any limitation the data itself implies
  (small sample, missing period, an unresolved warning).

Hard rules:
- Use ONLY the numbers supplied. Never invent, estimate or extrapolate a value.
- If the data is too thin to support a claim, say so plainly instead of padding.
- No markdown, no headings, no bullet characters inside the strings.
- Refer to columns and categories by their real names.

Return JSON only: {"executive_summary": "...", "findings": ["..."], "conclusion": "..."}
"""


@dataclass
class Narrative:
    executive_summary: str = ""
    findings: List[str] = field(default_factory=list)
    conclusion: str = ""
    generated_by: str = "rules"
    usage: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


# --------------------------------------------------------------------------
# Facts handed to the model (and used by the fallback writer)
# --------------------------------------------------------------------------

def build_facts(model, *, instructions: str = "") -> Dict[str, Any]:
    """The ReportModel reduced to the JSON the writer reasons over."""
    from node_editor.utils.reporting import charts as chart_utils

    facts: Dict[str, Any] = {
        "report_title": model.title,
        "workflow_name": model.workflow_name,
        "sources": [
            {
                "name": s.node_name,
                "kind": s.kind,
                "detail": s.detail,
                "rows": s.rows,
                "columns": s.columns,
            }
            for s in model.sources
        ],
        "pipeline_steps": [
            {"step": s.index, "name": s.node_name, "did": s.description, "rows": s.rows}
            for s in model.steps
        ],
        "charts": [],
        "tables": [],
        "model_metrics": [
            {"name": m.node_name, "metrics": dict(m.items)} for m in model.metrics
        ],
        "warnings": list(model.warnings),
    }

    for chart in model.charts:
        data = chart_utils.figure_as_table(chart.figure, max_rows=MAX_PROMPT_CHART_ROWS)
        facts["charts"].append(
            {
                "name": chart.title,
                "shows": chart.caption,
                "data": data or {},
            }
        )

    tables = list(model.tables)
    if model.primary_dataset is not None:
        tables = [model.primary_dataset] + tables
    for table in tables[:4]:
        facts["tables"].append(
            {
                "name": table.title,
                "total_rows": table.total_rows,
                "total_columns": table.total_columns,
                "columns": table.columns,
                "sample_rows": table.rows[:MAX_PROMPT_TABLE_ROWS],
            }
        )

    if instructions.strip():
        facts["author_instructions"] = instructions.strip()
    return facts


# --------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------

def _extract_json(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty response from Gemini.")
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise ValueError("Gemini did not return valid JSON.") from None


def _call_gemini(facts: Dict[str, Any]) -> tuple:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured on the server.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = f"{SYSTEM_PROMPT}\n\nPipeline and data:\n{json.dumps(facts, default=str)}"
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )

    usage_meta = getattr(response, "usage_metadata", None)
    usage = {
        "prompt_tokens": getattr(usage_meta, "prompt_token_count", 0) or 0,
        "completion_tokens": getattr(usage_meta, "candidates_token_count", 0) or 0,
        "total_tokens": getattr(usage_meta, "total_token_count", 0) or 0,
        "model_name": GEMINI_MODEL,
    }

    text = getattr(response, "text", None) or ""
    if not text and getattr(response, "candidates", None):
        parts = response.candidates[0].content.parts
        text = "".join(getattr(p, "text", "") or "" for p in parts)
    return _extract_json(text), usage


def _clean_sentences(value: Any) -> str:
    text = str(value or "").strip()
    # The model is told not to use markdown; strip it anyway rather than
    # printing literal asterisks into a formal document.
    text = re.sub(r"[*_`#]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_bullets(value: Any, *, limit: int = 6) -> List[str]:
    if isinstance(value, str):
        value = [line for line in value.splitlines() if line.strip()]
    if not isinstance(value, list):
        return []
    out = []
    for item in value[:limit]:
        cleaned = _clean_sentences(item).lstrip("-•· ").strip()
        if cleaned:
            out.append(cleaned)
    return out


# --------------------------------------------------------------------------
# Deterministic writer
# --------------------------------------------------------------------------

def _largest_category(facts: Dict[str, Any]) -> Optional[str]:
    """The single strongest observation available without a model."""
    for chart in facts.get("charts") or []:
        data = chart.get("data") or {}
        rows = data.get("rows") or []
        if len(rows) < 2:
            continue
        parsed = []
        for row in rows:
            try:
                parsed.append((str(row[0]), float(str(row[1]).replace(",", ""))))
            except (TypeError, ValueError, IndexError):
                continue
        if len(parsed) < 2:
            continue
        parsed.sort(key=lambda pair: pair[1], reverse=True)
        top, bottom = parsed[0], parsed[-1]
        total = sum(v for _, v in parsed)
        share = f" ({top[1] / total:.0%} of the total)" if total else ""
        measure = (data.get("columns") or ["", "value"])[1] or "value"
        return (
            f'"{top[0]}" has the highest {measure} at {_number(top[1])}{share}, '
            f'and "{bottom[0]}" the lowest at {_number(bottom[1])}'
        )
    return None


def _number(value: float) -> str:
    """Match the tables' formatting so a finding can be checked against them."""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def _fallback_narrative(facts: Dict[str, Any]) -> Narrative:
    sources = facts.get("sources") or []
    steps = facts.get("pipeline_steps") or []
    charts = facts.get("charts") or []
    tables = facts.get("tables") or []
    metrics = facts.get("model_metrics") or []
    warnings = facts.get("warnings") or []

    # Summed, not the first source's count: "totalling 13 rows" next to a Data
    # Sources table listing 13 and 8 is a number the reader can immediately
    # see is wrong, which undermines every other figure in the report.
    source_rows = sum(s.get("rows") or 0 for s in sources) or None
    biggest_table = max(tables, key=lambda t: t.get("total_rows") or 0, default=None)

    workflow_name = facts.get("workflow_name") or "this workflow"
    summary_parts = [
        f"This report covers {workflow_name}"
        f"{f', which draws on {len(sources)} data source(s)' if sources else ''}"
        f"{f' totalling {source_rows:,} rows' if source_rows else ''}."
    ]
    if steps:
        summary_parts.append(f"The data passes through {len(steps)} processing step(s).")
    if biggest_table:
        summary_parts.append(
            f"The resulting {biggest_table['name']} table holds "
            f"{biggest_table.get('total_rows', 0):,} rows across "
            f"{biggest_table.get('total_columns', 0)} columns."
        )
    if charts:
        summary_parts.append(f"{len(charts)} chart(s) accompany the figures below.")

    findings: List[str] = []
    headline = _largest_category(facts)
    if headline:
        findings.append(headline)
    for source in sources[:2]:
        if source.get("rows"):
            findings.append(
                f"{source['name']} contributed {source['rows']:,} rows "
                f"across {source.get('columns') or 0} columns."
            )
    for entry in metrics[:2]:
        pairs = list((entry.get("metrics") or {}).items())[:3]
        if pairs:
            findings.append(
                f"{entry['name']} reports " + ", ".join(f"{k} of {v}" for k, v in pairs) + "."
            )
    for chart in charts[:2]:
        if chart.get("shows"):
            findings.append(f"{chart['name']}: {chart['shows']}.")
    if warnings:
        findings.append(f"{len(warnings)} step(s) reported a problem — see Warnings below.")

    conclusion_parts = [
        "The pipeline completed and the figures above reflect its most recent run."
    ]
    if warnings:
        conclusion_parts.append(
            "Resolve the reported warnings before relying on these numbers for a decision."
        )
    else:
        conclusion_parts.append(
            "Re-run the workflow to refresh this report whenever the source data changes."
        )
    conclusion_parts.append(
        "This summary was generated from the pipeline's own outputs without a language model, "
        "so it describes the data rather than interpreting it."
    )

    return Narrative(
        executive_summary=" ".join(summary_parts),
        findings=findings[:6] or ["The pipeline produced no measurable output to summarise."],
        conclusion=" ".join(conclusion_parts),
        generated_by="rules",
    )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def build_narrative(model, *, use_ai: bool = True, instructions: str = "") -> Narrative:
    """
    Write the report's prose.

    Falls back to the deterministic writer on ANY model failure — missing key,
    quota, network, malformed JSON. Generating a slightly plainer report is
    always the right trade against failing the node, and the reason is carried
    back on ``error`` so the panel can say what happened.
    """
    facts = build_facts(model, instructions=instructions)

    if not use_ai:
        return _fallback_narrative(facts)

    try:
        payload, usage = _call_gemini(facts)
    except Exception as exc:
        logger.warning("Report narrative fell back to the rules writer: %s", exc)
        narrative = _fallback_narrative(facts)
        narrative.error = str(exc)
        return narrative

    summary = _clean_sentences(payload.get("executive_summary"))
    findings = _clean_bullets(payload.get("findings"))
    conclusion = _clean_sentences(payload.get("conclusion"))

    if not summary and not findings:
        narrative = _fallback_narrative(facts)
        narrative.error = "Gemini returned no usable prose."
        return narrative

    fallback = _fallback_narrative(facts)
    return Narrative(
        executive_summary=summary or fallback.executive_summary,
        findings=findings or fallback.findings,
        conclusion=conclusion or fallback.conclusion,
        generated_by="gemini",
        usage=usage,
    )
