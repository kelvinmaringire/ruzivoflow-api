---
title: "Your First Pipeline"
description: "Load a CSV, tidy columns, and export the result."
section: "tutorials"
section_title: "Tutorials"
slug: "first-pipeline"
order: 1
doc_type: "tutorial"
url: "/documentation/tutorials/first-pipeline/"
workflow: "Read CSV → Cleaning → Schema Editor → Save File"
images:
  - "/static/assets/documentation/tutorials/your_first_pipeline.webp"
last_updated: "2026-12-06"
---
# Your First Pipeline

Load a CSV, tidy columns, and export the result.

**Example workflow:** `Read CSV → Cleaning → Schema Editor → Save File`

![Screenshot of Your First Pipeline](/static/assets/documentation/tutorials/your_first_pipeline.webp)

## Goal

Produce a cleaned downloadable file from a CSV you uploaded to Documents.

## Steps

1. Create a workflow and drag **Read CSV**. Apply your file.
2. Add **Cleaning**. Connect Read CSV → Cleaning. Choose simple options (for example drop duplicates) and **Apply cleaning**.
3. Add **Schema Editor**. Rename or drop a column, then **Apply schema**.
4. Add **Save File**, connect it, pick CSV or Excel, and **Apply save**.

## Nodes used

- [Read CSV](/documentation/node-reference/read-csv/)
- [Cleaning](/documentation/node-reference/cleaning/)
- [Schema Editor](/documentation/node-reference/schema-editor/)
- [Save File](/documentation/node-reference/save-file/)
