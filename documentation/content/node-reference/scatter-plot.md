---
title: "Scatter Plot"
description: "Scatter chart for relationships between two numeric columns."
section: "node-reference"
section_title: "Node Reference"
slug: "scatter-plot"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 44
node_type: "targetAnchor"
aliases:
  - "scatter_plot"
  - "ScatterPlot"
url: "/documentation/node-reference/scatter-plot/"
images:
  - "/static/assets/documentation/visualization/scatter_plot.webp"
last_updated: "2026-12-06"
---
# Scatter Plot

Scatter chart for relationships between two numeric columns.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Scatter Plot node](/static/assets/documentation/visualization/scatter_plot.webp)

## In plain terms

A scatter plot places one dot per row, positioned by two numeric values — one on each axis — so you can visually spot relationships, clusters, or outliers between the two measures. For example, plotting "advertising spend" against "sales" might reveal whether more spending tends to produce more sales.

You can optionally color the dots by a category (like region or product type) to see whether the pattern differs across groups.

## When to use

Explore how two measures move together, optionally colored by category.

## Inputs

One upstream table.

## Outputs

Chart preview after **Apply scatter plot**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| X | `x_column` | string (column name) | Yes |  | First numeric column. |
| Y | `y_column` | string (column name) | Yes |  | Second numeric column. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the chart. |
| Draw style | `mode` | string (markers, lines, lines+markers, or markers+text) | No | markers | How points are drawn. |
| Marker size | `marker_size` | number (1–64) | No | a moderate size | Size of each point. |
| Color by | `color_column` | string (column name) | No | none — single color | Optional column used to color points. |
| Point labels | `text_column` | string (column name) | No | none | Optional text shown next to each point. Only used when Draw style is markers+text. |
| Label position | `text_position` | string (e.g. top center, bottom left) | No | top center | Where point labels are placed. Only used when Draw style is markers+text. |
| Group by | `group_column` | string (column name) | No | none | Optional column used to split points into separate series. |
| Group gap | `scatter_gap` | number (0–2) | No | none | Spacing between grouped series. Only used when Group by is set. |

## How to configure

1. Connect upstream data.
2. Pick X and Y (and optional color).
3. Click **Apply scatter plot**.

## Example workflow

```text
Read CSV → Scatter Plot
```

## Tips

- Remove extreme outliers upstream if they squash the view.
