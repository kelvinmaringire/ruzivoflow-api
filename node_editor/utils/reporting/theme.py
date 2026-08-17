"""
One palette and type scale, shared by the PDF renderer, the Word renderer and
the chart rasterizer, so a report looks like one document rather than three
tools that happened to run in sequence.

Deliberately a LIGHT palette even though the canvas is dark. The figures saved
on chart nodes are themed for the editor (plotly_dark, transparent
background); reproducing that on a page gives washed-out charts on white and
burns ink. Everything here is chosen for print and for on-screen reading of a
white page instead.
"""
from __future__ import annotations

# Text and rules.
INK = "#0f172a"          # near-black body text
INK_SOFT = "#475569"     # captions, table rules, axis labels
INK_FAINT = "#94a3b8"    # hairlines, footer
PAPER = "#ffffff"
PAPER_ALT = "#f1f5f9"    # zebra striping / table header fill
ACCENT = "#0369a1"       # headings and the cover rule
ACCENT_SOFT = "#e0f2fe"

# The orange in the Ruzivoflow mark (assets/ruzivoflow-logo.png), used for the
# letterhead rule so the band under the logo reads as part of the logo rather
# than as the first heading. Kept off body text: at 10pt on white it is well
# under the contrast floor that ACCENT clears comfortably.
BRAND = "#ff9800"

# Categorical series colours: Okabe–Ito, which stays distinguishable under all
# common colour-vision deficiencies and in greyscale print.
SERIES = (
    "#0072b2",  # blue
    "#e69f00",  # orange
    "#009e73",  # green
    "#cc79a7",  # pink
    "#56b4e9",  # sky
    "#d55e00",  # vermillion
    "#f0e442",  # yellow
    "#7f3b08",  # brown
)

# Sequential ramp for heatmaps — perceptually uniform, prints legibly.
SEQUENTIAL = "viridis"

# Chart geometry. Charts are rendered once at this size and scaled to the
# text column by each renderer, so a PDF and a DOCX of the same report show
# the same image at the same aspect ratio.
CHART_WIDTH_IN = 7.2
CHART_HEIGHT_IN = 3.9
CHART_DPI = 200

# Pixel size handed to Plotly's image export. Kept at the same aspect ratio as
# the inch geometry above, at roughly twice the print DPI so the figure stays
# sharp when a reader zooms into the PDF.
CHART_WIDTH_PX = int(CHART_WIDTH_IN * CHART_DPI)
CHART_HEIGHT_PX = int(CHART_HEIGHT_IN * CHART_DPI)

# Plotly template used when re-theming a saved figure for the page. The
# figures on the canvas are plotly_dark on transparent paper, which prints as
# washed-out charts on white and burns ink.
PLOTLY_PRINT_TEMPLATE = "plotly_white"

# Deliberately no "colorway": the series colours belong to the chart the user
# built, and Plotly Express bakes them onto each trace anyway. Only the
# chrome that would be invisible on white is changed — background, text,
# axes, gridlines — so the figure in the document is recognisably the figure
# on the canvas.
PLOTLY_PRINT_LAYOUT = {
    "template": PLOTLY_PRINT_TEMPLATE,
    "paper_bgcolor": PAPER,
    "plot_bgcolor": PAPER,
    "font": {"color": INK, "size": 13, "family": "Arial, Helvetica, sans-serif"},
    # The figure's own title is printed by the document as a heading, so it is
    # dropped here rather than repeated inside the image.
    "title": None,
    "margin": {"l": 70, "r": 30, "t": 20, "b": 70},
}


def series_color(index: int) -> str:
    return SERIES[index % len(SERIES)]
