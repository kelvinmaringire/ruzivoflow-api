"""
Lay the same ReportModel out as a Word document.

Deliberately a parallel implementation of render_pdf rather than a conversion
of its output: a .docx exists so the reader can edit it, which means real Word
headings (so the navigation pane and any generated table of contents work),
real table styles, and text that reflows — none of which survives a
PDF-to-Word conversion. The section order and wording come from sections.py,
so both formats stay in step.
"""
from __future__ import annotations

import io
from typing import Any, List, Optional

from docx import Document as DocxDocument
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from node_editor.utils.reporting import charts as chart_utils
from node_editor.utils.reporting import sections as section_utils
from node_editor.utils.reporting import theme

CONTENT_WIDTH_IN = 6.3
TABLE_STYLE = "Light Grid Accent 1"


def _rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color.lstrip("#").upper())


def _configure_base_styles(document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = _rgb(theme.INK)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for name, size in (("Heading 1", 16), ("Heading 2", 12.5)):
        style = document.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = _rgb(theme.ACCENT if name == "Heading 1" else theme.INK)
        style.font.bold = True


def _caption(document, text: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.font.size = Pt(8.5)
    run.font.italic = True
    run.font.color.rgb = _rgb(theme.INK_SOFT)
    paragraph.paragraph_format.space_after = Pt(10)


def _add_table(document, columns: List[str], rows: List[List[str]]) -> None:
    table = document.add_table(rows=1, cols=len(columns))
    try:
        table.style = TABLE_STYLE
    except KeyError:
        # A minimal python-docx template may not carry the accent styles.
        table.style = "Table Grid"
    table.autofit = True

    header = table.rows[0].cells
    for index, name in enumerate(columns):
        header[index].text = ""
        run = header[index].paragraphs[0].add_run(str(name))
        run.bold = True
        run.font.size = Pt(8.5)

    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row[: len(columns)]):
            cells[index].text = ""
            run = cells[index].paragraphs[0].add_run(str(value))
            run.font.size = Pt(8.5)


def _add_bullets(document, items: List[str]) -> None:
    for item in items:
        document.add_paragraph(str(item), style="List Bullet")


def _add_cover(document, model, sections) -> None:
    for _ in range(4):
        document.add_paragraph()

    title = document.add_paragraph()
    run = title.add_run(model.title)
    run.font.size = Pt(30)
    run.bold = True
    run.font.color.rgb = _rgb(theme.INK)

    if model.subtitle:
        subtitle = document.add_paragraph()
        sub_run = subtitle.add_run(model.subtitle)
        sub_run.font.size = Pt(13)
        sub_run.font.color.rgb = _rgb(theme.INK_SOFT)

    meta_lines = [f"Workflow: {model.workflow_name or '—'}"]
    if model.author:
        meta_lines.append(f"Prepared by: {model.author}")
    meta_lines.append(f"Generated: {model.generated_at.strftime('%d %B %Y, %H:%M UTC')}")
    for line in meta_lines:
        paragraph = document.add_paragraph()
        run = paragraph.add_run(line)
        run.font.size = Pt(9.5)
        run.font.color.rgb = _rgb(theme.INK_SOFT)
        paragraph.paragraph_format.space_after = Pt(2)

    headings = section_utils.enabled_headings(sections)
    if headings:
        document.add_paragraph()
        contents = document.add_paragraph()
        contents_run = contents.add_run("Contents")
        contents_run.bold = True
        contents_run.font.size = Pt(12.5)
        contents_run.font.color.rgb = _rgb(theme.INK)
        for index, heading in enumerate(headings, start=1):
            document.add_paragraph(f"{index}. {heading}", style="List Number")

    document.add_section(WD_SECTION.NEW_PAGE)


def _add_chart(document, chart, *, chart_theme: str = "print") -> None:
    document.add_heading(chart.title, level=2)
    png = chart_utils.render_figure_png(chart.figure, chart_theme=chart_theme)
    if png:
        document.add_picture(io.BytesIO(png), width=Inches(CONTENT_WIDTH_IN))
        document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if chart.caption:
            _caption(document, chart.caption)
        return

    data = chart_utils.figure_as_table(chart.figure)
    if data:
        _caption(document, f"{chart.caption} (shown as values)")
        _add_table(document, data["columns"], data["rows"])
        document.add_paragraph()
    else:
        _caption(document, f"{chart.caption} — no chart data was available.")


def _add_result_table(document, table) -> None:
    document.add_heading(table.title, level=2)
    note = f"{table.total_rows:,} rows × {table.total_columns} columns"
    if table.truncated_rows:
        note += f" — showing the first {len(table.rows)}"
    if table.truncated_columns:
        note += f", first {len(table.columns)} columns"
    _caption(document, note)
    _add_table(document, table.columns, table.rows)
    document.add_paragraph()


def render_docx(model, narrative, *, sections=None, chart_theme: str = "print") -> bytes:
    """Render the report and return the .docx bytes."""
    sections = sections or section_utils.DEFAULT_SECTIONS
    document = DocxDocument()
    _configure_base_styles(document)

    core = document.core_properties
    core.title = model.title
    core.author = model.author or "Ruzivoflow"
    core.comments = f"Generated from the {model.workflow_name} workflow."

    if sections.get("cover"):
        _add_cover(document, model, sections)

    if sections.get("executive_summary") and narrative.executive_summary:
        document.add_heading("Executive Summary", level=1)
        document.add_paragraph(narrative.executive_summary)

    if sections.get("introduction"):
        document.add_heading("Introduction", level=1)
        document.add_paragraph(section_utils.introduction_text(model))

    if sections.get("data_sources") and model.sources:
        document.add_heading("Data Sources", level=1)
        _add_table(
            document,
            ["Node", "Type", "Origin", "Rows", "Columns"],
            [
                [
                    s.node_name,
                    s.kind,
                    s.detail,
                    f"{s.rows:,}" if s.rows is not None else "—",
                    str(s.columns) if s.columns is not None else "—",
                ]
                for s in model.sources
            ],
        )
        document.add_paragraph()

    if sections.get("methodology") and model.steps:
        document.add_heading("Methodology", level=1)
        document.add_paragraph(section_utils.methodology_intro(model))
        _add_table(
            document,
            ["#", "Step", "What it did", "Rows out"],
            [
                [
                    str(step.index),
                    step.node_name,
                    step.description,
                    f"{step.rows:,}" if step.rows is not None else "—",
                ]
                for step in model.steps
            ],
        )
        document.add_paragraph()

    if sections.get("charts") and model.charts:
        document.add_heading("Analysis", level=1)
        for chart in model.charts:
            _add_chart(document, chart, chart_theme=chart_theme)

    if sections.get("tables"):
        result_tables = list(model.tables)
        if model.primary_dataset is not None:
            result_tables = [model.primary_dataset] + result_tables
        if result_tables:
            document.add_heading("Results", level=1)
            seen = set()
            for table in result_tables:
                if table.title in seen:
                    continue
                seen.add(table.title)
                _add_result_table(document, table)

    if sections.get("metrics") and model.metrics:
        document.add_heading("Model Performance", level=1)
        for entry in model.metrics:
            document.add_heading(entry.heading, level=2)
            _add_table(document, ["Metric", "Value"], [list(item) for item in entry.items])
            document.add_paragraph()

    if sections.get("findings") and narrative.findings:
        document.add_heading("Key Findings", level=1)
        _add_bullets(document, narrative.findings)

    if sections.get("conclusion") and narrative.conclusion:
        document.add_heading("Conclusion & Recommendations", level=1)
        document.add_paragraph(narrative.conclusion)

    if model.warnings:
        document.add_heading("Warnings", level=1)
        _add_bullets(document, model.warnings)

    if sections.get("appendix"):
        document.add_heading("Appendix", level=1)
        _add_table(
            document,
            ["Item", "Value"],
            [list(row) for row in section_utils.appendix_rows(model)],
        )
        _caption(
            document,
            "Narrative sections were written by "
            + ("Gemini" if narrative.generated_by == "gemini" else "Ruzivoflow")
            + " from this workflow's own outputs.",
        )

    buffer = io.BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return buffer.read()
