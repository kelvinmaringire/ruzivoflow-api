---
title: "Box Plot"
description: "Box-and-whisker view of spread and outliers."
section: "node-reference"
section_title: "Node Reference"
slug: "box-plot"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 52
node_type: "targetAnchor"
aliases:
  - "box_plot"
  - "BoxPlot"
url: "/documentation/node-reference/box-plot/"
images:
  - "/static/assets/documentation/visualization/box_plot.webp"
last_updated: "2026-12-06"
---
# Box Plot

Box-and-whisker view of spread and outliers.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Box Plot node](/static/assets/documentation/visualization/box_plot.webp)

## In plain terms

A box plot summarizes the spread of a set of numbers in one compact shape: the box shows where the middle half of your values sit, the line inside marks the typical (median) value, and the "whiskers" and dots extending out show the range and any unusually extreme values (outliers).

It's especially useful for comparing how a measure (like delivery time, or exam scores) is distributed across several categories side by side, rather than only looking at a single average number.

## When to use

Compare distributions across categories or measures.

## Inputs

One upstream table.

## Outputs

Chart preview after **Apply box plot**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Values | `y_columns` | array of strings (up to 12 column names) | Yes |  | Numeric column(s) to plot. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the chart. |
| Orientation | `orientation` | string (v or h) | No | v (vertical) | Whether boxes are drawn vertically or horizontally. |
| Show points | `boxpoints` | string (false, all, outliers, or suspectedoutliers) | No | outliers | Which individual data points are drawn alongside the box. |
| Show mean | `boxmean` | string (false, true, or sd) | No | false | Adds a mean line, optionally with a standard-deviation band. |
| Point jitter | `jitter` | number (0–1) | No | a small amount | Horizontal scatter applied to displayed points so they don't overlap. |
| Point offset | `pointpos` | number | No | -1.8 | How far displayed points are offset from the box. |
| Category | `category_column` | string (column name) | No | none — single box | Optional grouping column. |
| Group by | `group_column` | string (column name) | No | none | Optional column used to split each category into side-by-side boxes. |
| Group layout | `boxmode` | string (group or overlay) | No | group | When grouping is used, whether boxes sit side-by-side or overlap. |

## How to configure

1. Connect upstream data.
2. Choose value and optional group columns.
3. Click **Apply box plot**.

## Example workflow

```text
Read CSV → Box Plot
```

## Tips

- Great after Cleaning so outliers are intentional, not data errors.
