---
title: "Running Workflows"
description: "Run one node at a time, or run the whole connected graph from the toolbar."
section: "user-guide"
section_title: "User Guide"
slug: "running-workflows"
order: 3
doc_type: "guide"
url: "/documentation/user-guide/running-workflows/"
last_updated: "2026-12-06"
---
# Running Workflows

Run one node at a time, or run the whole connected graph from the toolbar.

## Run a single node

Open the node panel and click the primary **Apply** button for that node (for example **Apply filter** or **Apply bar chart**). The preview updates when the step finishes.

## Run the whole workflow

Use **Run** on the top transport bar to execute connected nodes in order. You can **Pause** or **Stop** while a run is in progress. **Clear** resets canvas run state when you need a clean slate.

## Common buttons

| Action | When to use |
| --- | --- |
| `Apply CSV / Excel / JSON` | Load a file from Documents into the workflow. |
| `Apply filter / cleaning / schema / …` | Run a transform on the upstream table. |
| `Apply aggregation / join / flatten` | Summarize, join, or explode nested lists. |
| `Apply bar chart / line chart / …` | Build an interactive chart from table columns. |
| `Apply (Python Code)` | Run your Python script on the input table. |
| `Apply training / evaluation / prediction` | Train, score, or predict with ML nodes. |
| `Apply save` | Export results as CSV, Excel, or JSON. |
| `Run (toolbar)` | Run the whole connected workflow from the transport bar. |

## Export as code

Click **Code** on the toolbar to open **Save Code**. Choose Python (`.py`) or Jupyter (`.ipynb`) and download a script generated from your workflow. This is separate from **Save File**, which exports table data.

> **Tip:** Code export may require a plan that includes that feature. If the button is locked, check your plan on the Pricing page.
