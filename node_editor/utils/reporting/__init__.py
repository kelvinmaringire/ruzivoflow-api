"""
Document reporting engine shared by the Report node.

Split by concern so each piece is testable on its own:

- ``collect``    — walk a workflow into a ReportModel (sources, steps, charts,
                   tables, metrics). Pure data, no rendering, no network.
- ``charts``     — a stored Plotly figure -> a print-ready PNG.
- ``narrative``  — the prose (executive summary / findings / conclusion),
                   written by Gemini when available and deterministically
                   otherwise.
- ``render_pdf`` / ``render_docx`` — the same ReportModel laid out as a PDF
                   (ReportLab) or a Word document (python-docx).

The split matters because only ``narrative`` can touch the network and only
the renderers know about page geometry — so the interesting logic (what goes
in the report, and how each node is described) is testable without producing
a single byte of PDF.
"""
from node_editor.utils.reporting.collect import (  # noqa: F401
    ReportModel,
    collect_report_model,
    describe_node,
)
from node_editor.utils.reporting.narrative import build_narrative  # noqa: F401
from node_editor.utils.reporting.render_docx import render_docx  # noqa: F401
from node_editor.utils.reporting.render_pdf import render_pdf  # noqa: F401

__all__ = [
    "ReportModel",
    "collect_report_model",
    "describe_node",
    "build_narrative",
    "render_docx",
    "render_pdf",
]
