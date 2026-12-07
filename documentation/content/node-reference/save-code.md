---
title: "Save Code"
description: "Export the current workflow graph as a downloadable Python script or Jupyter notebook."
section: "node-reference"
section_title: "Node Reference"
slug: "save-code"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 140
node_type: "targetAnchor"
aliases:
  - "save_code"
url: "/documentation/node-reference/save-code/"
images:
  - "/static/assets/documentation/miscellaneous/save_code.webp"
last_updated: "2026-12-06"
---
# Save Code

Export the current workflow graph as a downloadable Python script or Jupyter notebook.

**Category:** Miscellaneous · **Ports:** Input only (left-side port)

![Screenshot of the Save Code node](/static/assets/documentation/miscellaneous/save_code.webp)

## In plain terms

If you'd rather have runnable code than a data file, this turns your entire visual workflow into an actual Python script (or a Jupyter notebook) that performs the same steps you built on the canvas. It's accessed from the toolbar's **Code** button rather than dragged onto the canvas like other nodes.

This is handy if you want to hand the logic to a developer, run it outside Ruzivoflow, or just see what your point-and-click steps look like as real code.

## When to use

You want runnable code for this workflow instead of (or alongside) exported data.

## Inputs

None on the canvas — reads the whole connected graph, not a single upstream table.

## Outputs

A downloadable `.py` script, `.ipynb` notebook, or both.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Format | `export_format` | string (both, py, or ipynb) | No | both | Python (`.py`), Jupyter (`.ipynb`), or both. |
| Run before export | `execute_export` | boolean | No | false (preview only) | When on, the workflow is actually run to produce real output alongside the generated code. |
| Export name | `export_name` | string | No | the workflow's name, slugified | Base file name used for the generated script/notebook. |

## How to configure

1. Click **Code** on the toolbar (not a canvas node you drag in).
2. Choose Python, Jupyter, or both.
3. Download the generated file.

## Example workflow

```text
Read CSV → Filter → Save Code (toolbar)
```

## Tips

- This exports **code**. To export table **data**, use **Save File** instead.
- Code export may be limited on some plans — check Pricing if the button is locked.
