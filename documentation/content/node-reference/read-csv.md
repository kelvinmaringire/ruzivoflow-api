---
title: "Read CSV"
description: "Load a CSV file from Documents into your workflow as a table you can preview."
section: "node-reference"
section_title: "Node Reference"
slug: "read-csv"
doc_type: "node"
category: "Data"
category_order: 10
order: 4
node_type: "sourceAnchor"
aliases:
  - "read_csv"
url: "/documentation/node-reference/read-csv/"
images:
  - "/static/assets/documentation/data/read_csv.webp"
last_updated: "2026-12-06"
---
# Read CSV

Load a CSV file from Documents into your workflow as a table you can preview.

**Category:** Data · **Ports:** Output only (right-side port)

![Screenshot of the Read CSV node](/static/assets/documentation/data/read_csv.webp)

## In plain terms

A CSV file is just a spreadsheet saved in the simplest possible format — plain text with commas separating each column. This node opens one of your CSV files and turns it into a table you can see and work with on the canvas, the same way you'd open a spreadsheet in Excel.

This is usually the very first node in a workflow — the starting point that brings your raw data in before you clean, filter, or analyze it.

## When to use

Your data is in a `.csv` file. This is often the first step in a pipeline.

## Inputs

None — this is usually a starting node.

## Outputs

After **Apply CSV**, you get a table preview and basic stats (rows, columns, column names) for downstream nodes.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| File | `file_id` | integer (document ID) | Yes |  | The CSV file selected from Documents. |

## How to configure

1. Double-click the node to open its panel.
2. Choose a CSV from Documents (or upload one).
3. Click **Apply CSV** and check the preview.

## Example workflow

```text
Read CSV → Schema Editor → Save File
```

## Tips

- Only files you own in Documents appear in the picker.
- If the preview is empty, confirm the file uploaded successfully first.
