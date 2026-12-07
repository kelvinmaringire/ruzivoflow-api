---
title: "Bar Chart"
description: "Interactive bar chart from table columns."
section: "node-reference"
section_title: "Node Reference"
slug: "bar-chart"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 40
node_type: "targetAnchor"
aliases:
  - "bar_chart"
  - "BarChart"
url: "/documentation/node-reference/bar-chart/"
images:
  - "/static/assets/documentation/visualization/bar_chart.webp"
last_updated: "2026-12-06"
---
# Bar Chart

Interactive bar chart from table columns.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Bar Chart node](/static/assets/documentation/visualization/bar_chart.webp)

## In plain terms

A classic bar chart for comparing values across categories at a glance — for example, total sales per product, or number of signups per month. Taller bars mean bigger numbers.

Pick a category column for the X axis and a numeric column for the Y axis. If you're charting raw, unsummarized data, running it through **Aggregation** first usually gives cleaner, more readable bars.

## When to use

Compare categories—for example product vs total sales.

## Inputs

One upstream table.

## Outputs

A chart preview in the panel after **Apply bar chart**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| X axis / categories | `x_column` | string (column name) | Yes |  | Usually a category column. |
| Y axis / values | `y_column` | string (column name) | Yes |  | Usually a numeric column. |
| Theme | `theme` | string (plotly_dark, plotly, plotly_white, simple_white, ggplot2, seaborn, presentation, or none) | No | plotly_dark | Visual theme for the chart. |

## How to configure

1. Connect a table (often after Aggregation).
2. Pick axes and options.
3. Click **Apply bar chart**.

## Example workflow

```text
Read CSV → Aggregation → Bar Chart
```

## Tips

- Summarize large tables first so bars stay readable.
