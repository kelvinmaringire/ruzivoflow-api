---
title: "Read JSON"
description: "Load a JSON file and turn it into a workable table when possible."
section: "node-reference"
section_title: "Node Reference"
slug: "read-json"
doc_type: "node"
category: "Data"
category_order: 10
order: 2
node_type: "sourceAnchor"
aliases:
  - "read_json"
url: "/documentation/node-reference/read-json/"
images:
  - "/static/assets/documentation/data/read_json.webp"
last_updated: "2026-12-06"
---
# Read JSON

Load a JSON file and turn it into a workable table when possible.

**Category:** Data · **Ports:** Output only (right-side port)

![Screenshot of the Read JSON node](/static/assets/documentation/data/read_json.webp)

## In plain terms

JSON is a text format many websites and apps use to store and exchange data — you might have downloaded it from an API or an export button somewhere. This node reads a JSON file and tries to turn it into a normal row-and-column table, the same shape as a spreadsheet.

JSON files can be deeply "nested" — for example, one row might contain a list of several items inside it. If that happens, the table you get back may still have list-like columns; follow this node with **Flatten** to spread those lists out into their own rows.

## When to use

You have JSON from an export or API saved in Documents.

## Inputs

None — usually a starting node.

## Outputs

After **Apply JSON**, a table-style preview when the JSON can be normalized.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| File | `file_id` | integer (document ID) | Yes |  | The JSON file selected from Documents. |

## How to configure

1. Pick a JSON file from Documents.
2. Click **Apply JSON**.
3. If nested lists remain, follow with **Flatten**.

## Example workflow

```text
Read JSON → Flatten → Filter → Save File
```

## Tips

- Deeply nested JSON often needs **Flatten** before filters or joins.
