---
title: "Treemap"
description: "Hierarchical rectangles sized by value."
section: "node-reference"
section_title: "Node Reference"
slug: "treemap"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 54
node_type: "targetAnchor"
aliases:
  - "treemap"
url: "/documentation/node-reference/treemap/"
images:
  - "/static/assets/documentation/visualization/treemap.webp"
last_updated: "2026-12-06"
---
# Treemap

Hierarchical rectangles sized by value.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Treemap node](/static/assets/documentation/visualization/treemap.webp)

## In plain terms

A treemap shows nested categories as rectangles, where each rectangle's size represents its value — bigger rectangles mean bigger numbers. Rectangles are grouped inside their parent category, so you can see both the overall structure (like a company's departments) and each part's relative size at a glance.

You'll need a **Labels** column (the name of each block) and a **Parents** column (which larger category it belongs to) to build the hierarchy, plus an optional **Values** column to size the blocks by something numeric like budget or revenue.

## When to use

Nested categories with sizes—budgets, product trees, org breakdowns.

## Inputs

One upstream table.

## Outputs

Chart preview after **Apply treemap**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Labels | `labels_column` | string (column name) | Yes |  | Category labels. |
| Parents | `parents_column` | string (column name) | Yes |  | Parent category for hierarchy. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the chart. |
| Values | `values_column` | string (column name) | No | equal-sized blocks | Numeric size of each block. |
| Block labels | `textinfo` | string (label, text, value, current path, percent parent/entry/root, or combinations) | No | label | What text is shown on each block. |
| Value totals | `branchvalues` | string (remainder or total) | No | remainder | Whether a parent's value must equal the sum of its children (total) or can include its own remainder. |
| Path bar | `pathbar` | boolean | No | true | Shows a breadcrumb bar for navigating the hierarchy. |
| IDs | `ids_column` | string (column name) | No | derived from labels | Optional unique ID column, useful when labels repeat across branches. |
| Color scale | `colorscale` | string | No | none | Optional color gradient, using the same options as Heatmap. |
| Max depth | `maxdepth` | integer | No | show all levels | Limits how many hierarchy levels are shown at once. |

## How to configure

1. Connect hierarchical data.
2. Map labels, parents, and values.
3. Click **Apply treemap**.

## Example workflow

```text
Aggregation → Treemap
```

## Tips

- Parent/label pairs must form a consistent tree.
