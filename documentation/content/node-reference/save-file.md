---
title: "Save File"
description: "Export the current table as CSV, Excel, or JSON."
section: "node-reference"
section_title: "Node Reference"
slug: "save-file"
doc_type: "node"
category: "Data"
category_order: 10
order: 24
node_type: "targetAnchor"
aliases:
  - "save_file"
url: "/documentation/node-reference/save-file/"
images:
  - "/static/assets/documentation/data/save_file.webp"
last_updated: "2026-12-06"
---
# Save File

Export the current table as CSV, Excel, or JSON.

**Category:** Data · **Ports:** Input only (left-side port)

![Screenshot of the Save File node](/static/assets/documentation/data/save_file.webp)

## In plain terms

Once your workflow has produced the table you want, **Save File** is how you get it out of Ruzivoflow — as a downloadable CSV, Excel, or JSON file, ready to share, open elsewhere, or archive. This is typically the last node in a pipeline.

## When to use

End of a pipeline—download results or store them back in Documents.

## Inputs

One upstream table.

## Outputs

A downloadable file (and optional Documents copy, depending on options).

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Format | `format` | string (csv, json, or excel) | Yes |  | The file type to export. |
| File name | `file_name` | string | No | an auto-generated name | Name for the exported file, without an extension. |

## How to configure

1. Connect the table you want to export.
2. Choose format and options.
3. Click **Apply save**.

## Example workflow

```text
Read CSV → Filter → Save File
```

## Tips

- This exports **data**. To export workflow **code**, use the toolbar **Code** button instead.
