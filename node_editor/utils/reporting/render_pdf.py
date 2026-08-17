"""
Lay a ReportModel out as a PDF with ReportLab's Platypus flowables.

Platypus rather than a raw canvas because the whole point of the document is
that it flows: a table of unknown height, followed by a chart, followed by
prose, has to paginate itself and repeat table headers across a page break.
Page furniture (the header rule, page numbers) is drawn per page by
``_draw_page_furniture``, which is the one thing Platypus does not handle.
"""
from __future__ import annotations

import io
from typing import Any, List, Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from node_editor.utils.reporting import branding
from node_editor.utils.reporting import charts as chart_utils
from node_editor.utils.reporting import sections as section_utils
from node_editor.utils.reporting import theme

PAGE_SIZE = A4
MARGIN = 18 * mm
CONTENT_WIDTH = PAGE_SIZE[0] - 2 * MARGIN

#: Letterhead geometry. The mark is ~4.8:1, so 52 mm of width is about 11 mm
#: tall — big enough to read the wordmark in print, small enough that the
#: report title below it is still the first thing the eye lands on.
LOGO_WIDTH = 52 * mm
#: The mark repeated in the running header of pages 2+, at a size that reads
#: as a watermark rather than competing with the section headings. Small
#: enough that it clears the top of the sheet: the header band sits in the
#: margin, so the mark's height is what decides how close to the paper edge
#: the ink gets.
RUNNING_LOGO_WIDTH = 24 * mm


def _styles():
    base = getSampleStyleSheet()
    ink = colors.HexColor(theme.INK)
    soft = colors.HexColor(theme.INK_SOFT)
    accent = colors.HexColor(theme.ACCENT)

    return {
        "cover_title": ParagraphStyle(
            "CoverTitle", parent=base["Title"], fontSize=30, leading=36,
            textColor=ink, alignment=0, spaceAfter=6,
        ),
        "cover_subtitle": ParagraphStyle(
            "CoverSubtitle", parent=base["Normal"], fontSize=13, leading=18,
            textColor=soft, spaceAfter=4,
        ),
        "cover_meta": ParagraphStyle(
            "CoverMeta", parent=base["Normal"], fontSize=9.5, leading=15, textColor=soft,
        ),
        "letterhead_brand": ParagraphStyle(
            "LetterheadBrand", parent=base["Normal"], fontSize=10, leading=13,
            textColor=ink, fontName="Helvetica-Bold", alignment=2,
        ),
        "letterhead_contact": ParagraphStyle(
            # Right-aligned against the right margin, so the block squares off
            # with the logo on the left and the page edge on the right.
            "LetterheadContact", parent=base["Normal"], fontSize=8, leading=11.5,
            textColor=soft, alignment=2,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontSize=16, leading=20,
            textColor=accent, spaceBefore=14, spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontSize=12, leading=16,
            textColor=ink, spaceBefore=10, spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontSize=10, leading=15.5,
            textColor=ink, alignment=TA_JUSTIFY, spaceAfter=7,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["BodyText"], fontSize=10, leading=15,
            textColor=ink, spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontSize=8.5, leading=12,
            textColor=soft, spaceBefore=3, spaceAfter=10,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontSize=8, leading=10.5, textColor=ink,
        ),
        "cell_head": ParagraphStyle(
            "CellHead", parent=base["Normal"], fontSize=8, leading=10.5,
            textColor=colors.white, fontName="Helvetica-Bold",
        ),
    }


def _escape(text: Any) -> str:
    """Platypus parses its own mini-markup, so raw text has to be escaped."""
    return (
        str(text if text is not None else "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _letterhead(styles) -> List[Any]:
    """
    The logo and contact block that open the document.

    Laid out as a two-column table rather than stacked paragraphs because the
    two halves have to sit on one optical line — mark hard against the left
    margin, contact details hard against the right — which is what makes it
    read as a letterhead instead of as a heading with a caption. The brand rule
    underneath ties the band together and separates it from the title.

    Rendered even when the cover section is switched off: it is the letterhead,
    not part of the cover, and a report that opens straight into an executive
    summary still has to say who produced it.
    """
    details = branding.contact()
    lines = branding.contact_lines(details)
    logo = branding.logo_path()

    contact_cell: List[Any] = []
    if logo is not None:
        left: Any = Image(
            str(logo),
            width=LOGO_WIDTH,
            height=branding.logo_height_for(LOGO_WIDTH),
        )
        left.hAlign = "LEFT"
    else:
        # No mark on disk: set the brand as type rather than leaving a hole
        # where the letterhead should be. The name is repeated over the
        # contact block only in this case — when the mark is there it is
        # already saying the same word, six centimetres to the left.
        left = Paragraph(_escape(details.brand), styles["cover_title"])
        contact_cell.append(Paragraph(_escape(details.brand), styles["letterhead_brand"]))

    contact_cell.extend(
        Paragraph(_escape(line), styles["letterhead_contact"]) for line in lines
    )

    band = Table(
        [[left, contact_cell]],
        colWidths=[CONTENT_WIDTH * 0.45, CONTENT_WIDTH * 0.55],
        hAlign="LEFT",
    )
    band.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (0, 0), "MIDDLE"),
                ("VALIGN", (1, 0), (1, 0), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )

    rule = Table([[""]], colWidths=[CONTENT_WIDTH], rowHeights=[1.5])
    rule.setStyle(
        TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(theme.BRAND))])
    )

    return [band, Spacer(1, 4 * mm), rule]


def _draw_page_furniture(canvas, doc) -> None:
    """Running header and footer page number — everything except the cover."""
    if doc.page == 1:
        return
    canvas.saveState()
    top = PAGE_SIZE[1] - MARGIN + 5 * mm

    # The mark sits above the rule on the left, the report title beside it, so
    # a page torn out of the middle of the report still identifies itself.
    logo = branding.logo_path()
    title_x = MARGIN
    if logo is not None:
        height = branding.logo_height_for(RUNNING_LOGO_WIDTH)
        canvas.drawImage(
            str(logo),
            MARGIN,
            top + 1.5 * mm,
            width=RUNNING_LOGO_WIDTH,
            height=height,
            mask="auto",
        )
        title_x = MARGIN + RUNNING_LOGO_WIDTH + 4 * mm

    canvas.setStrokeColor(colors.HexColor(theme.INK_FAINT))
    canvas.setLineWidth(0.4)
    canvas.line(MARGIN, top, PAGE_SIZE[0] - MARGIN, top)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(theme.INK_SOFT))
    canvas.drawString(title_x, top + 2.5 * mm, doc.report_title[:80])
    canvas.drawRightString(
        PAGE_SIZE[0] - MARGIN, MARGIN - 8 * mm, f"Page {doc.page}"
    )
    canvas.restoreState()


def _table_flowable(
    columns: List[str],
    rows: List[List[str]],
    styles,
    *,
    weights: Optional[List[float]] = None,
) -> Table:
    """
    A striped, header-repeating table sized to the text column.

    ``weights`` gives columns relative widths. Equal widths are right for a
    data preview, where every column is as important as the next, but wrong
    for the methodology and data-source tables: their prose column carries a
    full sentence while its neighbours hold a number, and splitting the page
    evenly wraps that sentence into a ribbon three characters wide.
    """
    header = [Paragraph(_escape(c), styles["cell_head"]) for c in columns]
    body = [[Paragraph(_escape(cell), styles["cell"]) for cell in row] for row in rows]

    count = max(len(columns), 1)
    if weights and len(weights) == count and sum(weights) > 0:
        total = sum(weights)
        widths = [CONTENT_WIDTH * (w / total) for w in weights]
    else:
        widths = [CONTENT_WIDTH / count] * count

    table = Table(
        [header] + body,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(theme.ACCENT)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(theme.INK_FAINT)),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for index in range(1, len(body) + 1):
        if index % 2 == 0:
            style.append(
                ("BACKGROUND", (0, index), (-1, index), colors.HexColor(theme.PAPER_ALT))
            )
    table.setStyle(TableStyle(style))
    return table


def _chart_flowables(chart, styles, *, chart_theme: str = "print") -> List[Any]:
    """The chart image plus its caption, or the numbers when it can't be drawn."""
    png = chart_utils.render_figure_png(chart.figure, chart_theme=chart_theme)
    flowables: List[Any] = [Paragraph(_escape(chart.title), styles["h2"])]

    if png:
        # Charts are rasterized at a fixed aspect ratio (see theme), so
        # scaling to the text column keeps every figure the same shape.
        height = CONTENT_WIDTH * (theme.CHART_HEIGHT_IN / theme.CHART_WIDTH_IN)
        flowables.append(Image(io.BytesIO(png), width=CONTENT_WIDTH, height=height))
        if chart.caption:
            flowables.append(Paragraph(_escape(chart.caption), styles["caption"]))
    else:
        data = chart_utils.figure_as_table(chart.figure)
        if data:
            flowables.append(
                Paragraph(
                    _escape(f"{chart.caption} (shown as values)"), styles["caption"]
                )
            )
            flowables.append(_table_flowable(data["columns"], data["rows"], styles))
            flowables.append(Spacer(1, 5 * mm))
        else:
            flowables.append(
                Paragraph(
                    _escape(f"{chart.caption} — no chart data was available."),
                    styles["caption"],
                )
            )
    # KeepTogether stops a heading stranding itself at the foot of a page,
    # away from the figure it names.
    return [KeepTogether(flowables)]


def _table_section(table, styles) -> List[Any]:
    note = f"{table.total_rows:,} rows × {table.total_columns} columns"
    if table.truncated_rows:
        note += f" — showing the first {len(table.rows)}"
    if table.truncated_columns:
        note += f", first {len(table.columns)} columns"

    return [
        Paragraph(_escape(table.title), styles["h2"]),
        Paragraph(_escape(note), styles["caption"]),
        _table_flowable(table.columns, table.rows, styles),
        Spacer(1, 6 * mm),
    ]


def _cover(model, styles, sections) -> List[Any]:
    # Less air above the title than a bare cover would want: the letterhead
    # already occupies the top of the sheet, and the title needs to sit close
    # enough to it to read as the same block.
    story: List[Any] = [
        Spacer(1, 26 * mm),
        Paragraph(_escape(model.title), styles["cover_title"]),
    ]
    rule = Table([[""]], colWidths=[CONTENT_WIDTH], rowHeights=[2])
    rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(theme.ACCENT))]))
    story.append(rule)
    story.append(Spacer(1, 7 * mm))

    if model.subtitle:
        story.append(Paragraph(_escape(model.subtitle), styles["cover_subtitle"]))

    meta = [f"Workflow: {model.workflow_name or '—'}"]
    if model.author:
        meta.append(f"Prepared by: {model.author}")
    meta.append(f"Generated: {model.generated_at.strftime('%d %B %Y, %H:%M UTC')}")
    story.append(Spacer(1, 4 * mm))
    for line in meta:
        story.append(Paragraph(_escape(line), styles["cover_meta"]))

    headings = section_utils.enabled_headings(sections)
    if headings:
        story.append(Spacer(1, 16 * mm))
        story.append(Paragraph("Contents", styles["h2"]))
        story.append(
            ListFlowable(
                [
                    ListItem(Paragraph(_escape(h), styles["bullet"]), leftIndent=12)
                    for h in headings
                ],
                bulletType="1",
                leftIndent=14,
            )
        )
    story.append(PageBreak())
    return story


def render_pdf(model, narrative, *, sections=None, chart_theme: str = "print") -> bytes:
    """Render the report and return the PDF bytes."""
    sections = sections or section_utils.DEFAULT_SECTIONS
    styles = _styles()
    story: List[Any] = _letterhead(styles)

    if sections.get("cover"):
        story.extend(_cover(model, styles, sections))
    else:
        # Without a cover the letterhead would butt straight into the first
        # heading, which reads as a header rule rather than a letterhead.
        story.append(Spacer(1, 8 * mm))

    if sections.get("executive_summary") and narrative.executive_summary:
        story.append(Paragraph("Executive Summary", styles["h1"]))
        story.append(Paragraph(_escape(narrative.executive_summary), styles["body"]))

    if sections.get("introduction"):
        story.append(Paragraph("Introduction", styles["h1"]))
        story.append(Paragraph(_escape(section_utils.introduction_text(model)), styles["body"]))

    if sections.get("data_sources") and model.sources:
        story.append(Paragraph("Data Sources", styles["h1"]))
        rows = [
            [
                s.node_name,
                s.kind,
                s.detail,
                f"{s.rows:,}" if s.rows is not None else "—",
                str(s.columns) if s.columns is not None else "—",
            ]
            for s in model.sources
        ]
        story.append(
            _table_flowable(
                ["Node", "Type", "Origin", "Rows", "Columns"],
                rows,
                styles,
                weights=[2.2, 1.6, 5.0, 1.1, 1.1],
            )
        )
        story.append(Spacer(1, 6 * mm))

    if sections.get("methodology") and model.steps:
        story.append(Paragraph("Methodology", styles["h1"]))
        story.append(Paragraph(_escape(section_utils.methodology_intro(model)), styles["body"]))
        rows = [
            [
                str(step.index),
                step.node_name,
                step.description,
                f"{step.rows:,}" if step.rows is not None else "—",
            ]
            for step in model.steps
        ]
        story.append(
            _table_flowable(
                ["#", "Step", "What it did", "Rows out"],
                rows,
                styles,
                weights=[0.5, 2.4, 6.0, 1.1],
            )
        )
        story.append(Spacer(1, 6 * mm))

    if sections.get("charts") and model.charts:
        story.append(Paragraph("Analysis", styles["h1"]))
        for chart in model.charts:
            story.extend(_chart_flowables(chart, styles, chart_theme=chart_theme))

    if sections.get("tables"):
        result_tables = list(model.tables)
        if model.primary_dataset is not None:
            result_tables = [model.primary_dataset] + result_tables
        if result_tables:
            story.append(Paragraph("Results", styles["h1"]))
            seen = set()
            for table in result_tables:
                if table.title in seen:
                    continue
                seen.add(table.title)
                story.extend(_table_section(table, styles))

    if sections.get("metrics") and model.metrics:
        story.append(Paragraph("Model Performance", styles["h1"]))
        for entry in model.metrics:
            story.append(Paragraph(_escape(entry.heading), styles["h2"]))
            story.append(
                _table_flowable(["Metric", "Value"], [list(item) for item in entry.items], styles)
            )
            story.append(Spacer(1, 5 * mm))

    if sections.get("findings") and narrative.findings:
        story.append(Paragraph("Key Findings", styles["h1"]))
        story.append(
            ListFlowable(
                [
                    ListItem(Paragraph(_escape(item), styles["bullet"]), leftIndent=12)
                    for item in narrative.findings
                ],
                bulletType="bullet",
                start="•",
                leftIndent=14,
            )
        )
        story.append(Spacer(1, 4 * mm))

    if sections.get("conclusion") and narrative.conclusion:
        story.append(Paragraph("Conclusion & Recommendations", styles["h1"]))
        story.append(Paragraph(_escape(narrative.conclusion), styles["body"]))

    if model.warnings:
        story.append(Paragraph("Warnings", styles["h1"]))
        story.append(
            ListFlowable(
                [
                    ListItem(Paragraph(_escape(w), styles["bullet"]), leftIndent=12)
                    for w in model.warnings
                ],
                bulletType="bullet",
                start="•",
                leftIndent=14,
            )
        )

    if sections.get("appendix"):
        story.append(Paragraph("Appendix", styles["h1"]))
        story.append(
            _table_flowable(
                ["Item", "Value"],
                [list(row) for row in section_utils.appendix_rows(model)],
                styles,
                weights=[1.0, 2.5],
            )
        )
        story.append(Spacer(1, 4 * mm))
        story.append(
            Paragraph(
                _escape(
                    "Narrative sections were written by "
                    + ("Gemini" if narrative.generated_by == "gemini" else "Ruzivoflow")
                    + " from this workflow's own outputs."
                ),
                styles["caption"],
            )
        )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=PAGE_SIZE,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title=model.title,
        author=model.author or "Ruzivoflow",
    )
    doc.report_title = model.title
    doc.build(story, onFirstPage=_draw_page_furniture, onLaterPages=_draw_page_furniture)
    buffer.seek(0)
    return buffer.read()
