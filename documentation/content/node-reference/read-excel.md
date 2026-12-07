---
title: "Read Excel"
description: "Load an Excel workbook (.xlsx / .xls) from Documents as a table."
section: "node-reference"
section_title: "Node Reference"
slug: "read-excel"
doc_type: "node"
category: "Data"
category_order: 10
order: 6
node_type: "sourceAnchor"
aliases:
  - "read_excel"
url: "/documentation/node-reference/read-excel/"
images:
  - "/static/assets/documentation/data/read_excel.webp"
last_updated: "2026-12-06"
---
# Read Excel

Load an Excel workbook (`.xlsx` / `.xls`) from Documents as a table.

**Category:** Data · **Ports:** Output only (right-side port)

![Screenshot of the Read Excel node](/static/assets/documentation/data/read_excel.webp)

## In plain terms

This node opens a spreadsheet file (the kind you'd normally view in Microsoft Excel or Google Sheets) and turns it into a table on the canvas, just like Read CSV does for CSV files.

If your workbook has more than one tab/sheet, you can tell it which one to use — otherwise it grabs the first sheet automatically.

## When to use

Your source data lives in a spreadsheet. Same idea as Read CSV.

## Inputs

None — usually a starting node.

## Outputs

After **Apply Excel**, a table preview and column stats for the next steps.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| File | `file_id` | integer (document ID) | Yes |  | The Excel document selected from Documents, identified by `file_id`. |
| Sheet | `sheet_name` | string | No | first sheet in the workbook | Name of the worksheet to read, `sheet_name`. If omitted, or if the name does not match any sheet in the workbook, the first sheet is used instead — nothing fails. |

## How to configure

1. Open the node and pick an Excel file from Documents.
2. Choose a sheet if asked.
3. Click **Apply Excel**.

## Example workflow

```text
Read Excel → Cleaning → Aggregation → Bar Chart
```

## Tips

- Large sheets may take a moment to preview.
- Prefer one tidy header row at the top of the sheet.
