---
title: "Heatmap"
description: "Color grid for intensity across two dimensions."
section: "node-reference"
section_title: "Node Reference"
slug: "heatmap"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 48
node_type: "targetAnchor"
aliases:
  - "heatmap"
url: "/documentation/node-reference/heatmap/"
images:
  - "/static/assets/documentation/visualization/heatmap.webp"
last_updated: "2026-12-06"
---
# Heatmap

Color grid for intensity across two dimensions.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Heatmap node](/static/assets/documentation/visualization/heatmap.webp)

## In plain terms

A heatmap is a grid of colored cells where the color intensity represents a number — darker or brighter cells mean higher (or lower) values, depending on the color scale you pick. It's a fast way to spot patterns across two dimensions, like which hour of which day of the week gets the most website visits.

You'll need three columns: one for each axis of the grid, and one numeric column supplying the color/intensity value for each cell.

## When to use

Show patterns like hour × day or feature × feature strength.

## Inputs

One upstream table.

## Outputs

Chart preview after **Apply heatmap**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| X | `x_column` | string (column name) | Yes |  | First dimension. |
| Y | `y_column` | string (column name) | Yes |  | Second dimension. |
| Value | `z_column` | string (column name) | Yes |  | Numeric intensity. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the chart. |
| Color scale | `colorscale` | string (Viridis, Cividis, Plasma, and 13 more) | No | Viridis | The color gradient used to represent intensity. |
| Show color legend | `showscale` | boolean | No | true | Displays the color scale legend beside the chart. |
| Reverse color scale | `reversescale` | boolean | No | false | Flips the direction of the color gradient. |
| Hover on empty cells | `hoverongaps` | boolean | No | false | Whether hovering shows a tooltip over cells with no value. |

## How to configure

1. Connect a table with X, Y, and value columns.
2. Map the fields.
3. Click **Apply heatmap**.

## Example workflow

```text
Aggregation → Heatmap
```

## Tips

- Aggregation often helps produce a clean grid.
