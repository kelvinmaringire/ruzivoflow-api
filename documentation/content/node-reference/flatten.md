---
title: "Flatten"
description: "Turn nested list columns into one row per list item."
section: "node-reference"
section_title: "Node Reference"
slug: "flatten"
doc_type: "node"
category: "Data"
category_order: 10
order: 12
node_type: "sourceTargetAnchor"
aliases:
  - "flatten"
  - "flatten_records"
url: "/documentation/node-reference/flatten/"
images:
  - "/static/assets/documentation/data/flatten.webp"
  - "/static/assets/documentation/data/flatten2.webp"
last_updated: "2026-12-06"
---
# Flatten

Turn nested list columns into one row per list item.

**Category:** Data · **Ports:** Input and output (left + right ports)

![Screenshot of the Flatten node (1)](/static/assets/documentation/data/flatten.webp)

![Screenshot of the Flatten node (2)](/static/assets/documentation/data/flatten2.webp)

## In plain terms

Some data comes with columns that hold a whole list of things inside a single cell — for example, one order row might contain a list of every item in that order. Most tools (filters, charts, joins) expect one value per cell, not a hidden list.

**Flatten** expands a list column so each item in the list gets its own row, repeating the rest of that row's information alongside it. Think of it like un-stacking a pile of items so you can see and work with each one individually.

## When to use

A column holds a list of objects and you need a flat table for filters, joins, or charts.

## Inputs

One upstream table that already has a preview.

## Outputs

A flatter table with parent fields repeated on each expanded row.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Columns to expand | `nested_columns` | array of strings (column names) | No | none selected — no columns expanded | Which nested list columns to explode into their own rows. |

## How to configure

1. Connect an upstream Read or transform node.
2. Choose the nested columns to expand.
3. Click **Apply flatten**.

## Example workflow

```text
Read JSON → Flatten → Schema Editor
```

## Tips

- Expand one nesting level at a time if the structure is deep.
