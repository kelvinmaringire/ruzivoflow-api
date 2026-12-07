---
title: "Pie Chart"
description: "Pie or donut chart for part-to-whole breakdowns."
section: "node-reference"
section_title: "Node Reference"
slug: "pie-chart"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 46
node_type: "targetAnchor"
aliases:
  - "pie_chart"
  - "PieChart"
url: "/documentation/node-reference/pie-chart/"
images:
  - "/static/assets/documentation/visualization/pie_chart.webp"
last_updated: "2026-12-06"
---
# Pie Chart

Pie or donut chart for part-to-whole breakdowns.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Pie Chart node](/static/assets/documentation/visualization/pie_chart.webp)

## In plain terms

A pie (or donut) chart shows how a whole is divided into parts — like what percentage of total sales came from each region. Each slice's size represents its share of the total.

Pie charts work best with just a handful of categories; if you have many, the slices become too thin to read and a **Bar Chart** will communicate the same information far more clearly.

## When to use

Show share of a few categories (avoid dozens of slices).

## Inputs

One upstream table.

## Outputs

Chart preview after **Apply pie chart**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Labels | `labels_column` | string (column name) | Yes |  | Category names. |
| Values | `values_column` | string (column name) | Yes |  | Numeric sizes for each slice. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the chart. |
| Donut hole | `hole` | number (0–0.95) | No | 0 (full pie) | Size of the center hole — above 0 turns the pie into a donut chart. |
| Slice labels | `textinfo` | string (none, label, percent, value, or combinations) | No | label+percent | What text is shown on each slice. |
| Label position | `textposition` | string (auto, inside, outside, or none) | No | auto | Where slice labels are placed. |
| Inside label angle | `insidetextorientation` | string (auto, horizontal, radial, or tangential) | No | auto | Orientation of labels placed inside slices. |
| Hover info | `hoverinfo` | string (label+percent, label+percent+name, label+value, all, none, or skip) | No | label+percent | What appears in the tooltip on hover. |
| Auto margin | `automargin` | boolean | No | true | Automatically adjusts spacing so labels are not cut off. |

## How to configure

1. Connect a small categorized table.
2. Pick labels and values.
3. Click **Apply pie chart**.

## Example workflow

```text
Aggregation → Pie Chart
```

## Tips

- Prefer a bar chart when you have many categories.
