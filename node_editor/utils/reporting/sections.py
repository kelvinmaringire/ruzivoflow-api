"""
Which sections a report contains, and the boilerplate each one carries.

Shared by both renderers so a PDF and a DOCX of the same run have the same
sections, in the same order, with the same headings — the format is a choice
of container, not a different document.
"""
from __future__ import annotations

from typing import Any, Dict, List

#: Ordered (key, heading). The key is what formData.sections toggles.
SECTION_ORDER = (
    ("cover", "Cover"),
    ("executive_summary", "Executive Summary"),
    ("introduction", "Introduction"),
    ("data_sources", "Data Sources"),
    ("methodology", "Methodology"),
    ("charts", "Analysis"),
    ("tables", "Results"),
    ("metrics", "Model Performance"),
    ("findings", "Key Findings"),
    ("conclusion", "Conclusion & Recommendations"),
    ("appendix", "Appendix"),
)

SECTION_KEYS = tuple(key for key, _ in SECTION_ORDER)

#: Everything on unless the node says otherwise — a report that silently
#: omitted its findings because a key was missing from formData would be worse
#: than one that includes a section the user then turns off.
DEFAULT_SECTIONS = {key: True for key in SECTION_KEYS}


def resolve_sections(form_data: Dict[str, Any]) -> Dict[str, bool]:
    """Merge the node's section toggles over the defaults."""
    sections = dict(DEFAULT_SECTIONS)
    configured = (form_data or {}).get("sections")
    if isinstance(configured, dict):
        for key in SECTION_KEYS:
            if key in configured:
                sections[key] = bool(configured[key])
    return sections


def enabled_headings(sections: Dict[str, bool]) -> List[str]:
    """Headings for the table of contents, cover excluded."""
    return [
        heading
        for key, heading in SECTION_ORDER
        if key != "cover" and key != "appendix" and sections.get(key)
    ]


def introduction_text(model) -> str:
    """The Introduction body, derived from the pipeline rather than invented."""
    source_names = [s.node_name for s in model.sources]
    if source_names:
        origin = (
            f"It draws on {len(source_names)} data source"
            f"{'s' if len(source_names) != 1 else ''}: {', '.join(source_names)}."
        )
    else:
        origin = "No upstream data source is recorded for this workflow."

    steps = (
        f"The data passes through {len(model.steps)} processing step"
        f"{'s' if len(model.steps) != 1 else ''} before reaching the figures below."
        if model.steps
        else ""
    )
    outputs = []
    if model.charts:
        outputs.append(f"{len(model.charts)} chart{'s' if len(model.charts) != 1 else ''}")
    if model.tables:
        outputs.append(f"{len(model.tables)} result table{'s' if len(model.tables) != 1 else ''}")
    if model.metrics:
        outputs.append("model performance metrics")
    produced = f"It produces {', '.join(outputs)}." if outputs else ""

    return " ".join(
        part
        for part in (
            f'This report documents the "{model.workflow_name}" data workflow.',
            origin,
            steps,
            produced,
        )
        if part
    )


def methodology_intro(model) -> str:
    return (
        "The steps below are listed in the order the workflow executes them. "
        "Each row states what that step did to the data and the shape of the "
        "table it produced."
    )


def appendix_rows(model) -> List[tuple]:
    """(label, value) facts for the appendix table."""
    rows = [
        ("Workflow", model.workflow_name or "—"),
        ("Nodes reported", str(model.node_count)),
        ("Data sources", str(len(model.sources))),
        ("Processing steps", str(len(model.steps))),
        ("Charts", str(len(model.charts))),
        ("Result tables", str(len(model.tables))),
        ("Generated", model.generated_at.strftime("%Y-%m-%d %H:%M UTC")),
    ]
    if model.author:
        rows.insert(1, ("Prepared by", model.author))
    return rows
