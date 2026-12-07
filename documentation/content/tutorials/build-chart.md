---
title: "Build a Chart"
description: "Turn a table into an interactive Plotly chart on the canvas."
section: "tutorials"
section_title: "Tutorials"
slug: "build-chart"
order: 3
doc_type: "tutorial"
url: "/documentation/tutorials/build-chart/"
workflow: "Read CSV → Aggregation → Bar Chart"
images:
  - "/static/assets/documentation/tutorials/build_a_chart.webp"
  - "/static/assets/documentation/tutorials/build_a_chart2.webp"
last_updated: "2026-12-06"
---
# Build a Chart

Turn a table into an interactive Plotly chart on the canvas.

**Example workflow:** `Read CSV → Aggregation → Bar Chart`

![Screenshot of Build a Chart (1)](/static/assets/documentation/tutorials/build_a_chart.webp)

![Screenshot of Build a Chart (2)](/static/assets/documentation/tutorials/build_a_chart2.webp)

## Steps

1. Load data with **Read CSV** (or Excel/JSON) and Apply.
2. Optional: **Aggregation** to summarize categories before charting.
3. Add **Bar Chart** (or Line, Pie, …). Connect the upstream table.
4. Pick X/Y (or labels/values), then click **Apply bar chart** (or the matching chart Apply button).

## Tip

> **Note:** Charts need clear columns. If a field is missing from the dropdown, Apply the upstream node so column names refresh.

## Nodes used

- [Read CSV](/documentation/node-reference/read-csv/)
- [Aggregation](/documentation/node-reference/aggregation/)
- [Bar Chart](/documentation/node-reference/bar-chart/)
