---
title: "Python Code"
description: "Run custom Python on the upstream table when built-in nodes are not enough."
section: "node-reference"
section_title: "Node Reference"
slug: "python-code"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 100
node_type: "sourceTargetAnchor"
aliases:
  - "python_code"
url: "/documentation/node-reference/python-code/"
images:
  - "/static/assets/documentation/miscellaneous/python_code.webp"
last_updated: "2026-12-06"
---
# Python Code

Run custom Python on the upstream table when built-in nodes are not enough.

**Category:** Miscellaneous · **Ports:** Input and output (left + right ports)

![Screenshot of the Python Code node](/static/assets/documentation/miscellaneous/python_code.webp)

## In plain terms

For the rare cases where the built-in nodes can't quite do what you need, **Python Code** lets you write your own custom logic in the Python programming language and run it directly on your table.

If you're not comfortable writing code yourself, you can ask the built-in AI assistant to draft the script for you from a plain-English description — just make sure to read through anything it generates before clicking Apply, the same way you'd proofread anything before publishing it.

## When to use

You need special logic, feature engineering, or a quick analysis script.

## Inputs

One upstream table (as an input data frame in code).

## Outputs

An output table from your script after **Apply**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Code | `code` | string (Python source) | Yes |  | Python that reads the input table and writes the output table. |
| AI prompt | `llm_prompt` | string | No | none | The last prompt used to ask the AI assistant to draft this code, kept for reference. |

## How to configure

1. Connect upstream data.
2. Write code or use **AI** to generate a draft.
3. Review carefully, then **Apply**.

## Example workflow

```text
Read CSV → Python Code → Save File
```

## Tips

- Always review AI-generated code before Apply.
- Check the logs panel if something fails.
