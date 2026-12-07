---
title: "Line Chart"
description: "Interactive line chart for trends over a continuous axis."
section: "node-reference"
section_title: "Node Reference"
slug: "line-chart"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 42
node_type: "targetAnchor"
aliases:
  - "line_chart"
  - "LineChart"
url: "/documentation/node-reference/line-chart/"
images:
  - "/static/assets/documentation/visualization/line_chart.webp"
last_updated: "2026-12-06"
---
# Line Chart

Interactive line chart for trends over a continuous axis.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Line Chart node](/static/assets/documentation/visualization/line_chart.webp)

## In plain terms

A line chart connects points into a continuous line, which makes it the natural choice for showing how something changes over time or in sequence — like revenue by month, or temperature by day.

Pick a column for the horizontal axis (often a date) and one or more numeric columns to trace as lines. If your line looks broken up or jumps around oddly, your data is likely out of order or needs sorting/summarizing first.

## When to use

Show change over time or sequence with one or more series.

## Inputs

One upstream table.

## Outputs

Chart preview after **Apply line chart**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| X axis | `x_column` | string (column name) | Yes |  | Often a date or sequence column. |
| Y axis | `y_column` | string (column name) | Yes |  | Numeric series to plot. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the chart. |
| Draw style | `mode` | string (lines, markers, or lines+markers) | No | lines | Whether points are connected with lines, shown as markers, or both. |
| Line shape | `line_shape` | string (linear, spline, vhv, hvh, vh, or hv) | No | linear | The curve style used to connect points. |
| Line style | `line_dash` | string (solid, dash, dot, or dashdot) | No | solid | The line's dash pattern. |
| Connect gaps | `connect_gaps` | boolean | No | false | When on, missing values are bridged instead of leaving a break in the line. |

## How to configure

1. Connect upstream data.
2. Choose X/Y columns.
3. Click **Apply line chart**.

## Example workflow

```text
Read CSV → Line Chart
```

## Tips

- Sort or aggregate time data upstream if points look scrambled.
