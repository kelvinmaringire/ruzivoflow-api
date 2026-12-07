---
title: "AI Assistant"
description: "Describe the workflow you want in plain English — or attach a file and ask — and let it build or extend the graph for you."
section: "node-reference"
section_title: "Node Reference"
slug: "ai-assistant"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 144
node_type: "sourceTargetAnchor"
aliases:
  - "ai_assistant"
  - "aiAssistant"
url: "/documentation/node-reference/ai-assistant/"
images:
  - "/static/assets/documentation/miscellaneous/ai_assistant.webp"
last_updated: "2026-12-06"
---
# AI Assistant

Describe the workflow you want in plain English — or attach a file and ask — and let it build or extend the graph for you.

**Category:** Miscellaneous · **Ports:** Input and output (left + right ports)

![Screenshot of the AI Assistant node](/static/assets/documentation/miscellaneous/ai_assistant.webp)

## In plain terms

Building a workflow node-by-node means picking each node, wiring it to the right input, and filling in its settings yourself. The AI Assistant skips most of that: describe what you want ("read this CSV, clean it, and chart signups by region") and it plans a matching chain of nodes, wires them together, and fills in what it can figure out from your data — for example picking real column names from a preview of your file.

It only ever uses node types that actually exist in this app, the same catalog you see in the node library. If it can't tell what a setting should be, it leaves that node flagged rather than guessing, so you know to open it and finish it yourself before running the workflow.

## When to use

You want to bootstrap a new workflow quickly, aren't sure which nodes to chain together, or want help extending or fixing an existing canvas without wiring every node by hand.

## Inputs

Not a canvas node — this is a prompt panel in the node library. Its "input" is the text you type (20–2000 characters) plus, optionally, one or more Documents you attach for it to read.

## Outputs

New nodes and connections added directly to your canvas, plus a short explanation of what it built or changed. If it flags a node as still needing configuration, finish that setting yourself before running the workflow.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Prompt | `prompt` | string (20–2000 characters) | Yes |  | Plain-English description of what you want built, changed, or explained. Be specific — mention real column names, the chart type, or the model target column if you know them. |
| Attached documents | `document_ids` | array of document IDs | No | none | Files from Documents for the assistant to read. A preview (columns, sample rows) is shown to it so it can pick sensible defaults, like which reader node to use and which columns to reference. |

## How a request is handled

One request goes through a fixed pipeline before anything lands on your canvas.

| Name | Key | Description |
| --- | --- | --- |
| Validate | `validate` | Checks your prompt length and that you own (or have access to) any attached documents. |
| Build context | `context` | Gathers the node catalog available on your plan, a preview of any attached document, and a snapshot of your current canvas if you're extending an existing workflow. |
| Generate | `generate` | Sends that context off and gets back a proposed set of nodes and connections as structured data — a plan, not a script that runs on its own. |
| Self-correct | `self-correct` | The plan is checked against the same connection rules the canvas enforces — for example, most nodes accept only one incoming wire. A connection that breaks a rule is sent back for a fix, up to two attempts, before anything is saved. |
| Add to canvas | `materialize` | Once the plan is clean, the nodes and connections are actually created. Any node still missing a setting it needs to run is flagged in the response. |

## How to configure

1. Open the node library and expand the AI Assistant panel at the top.
2. Optionally attach one or more files from Documents.
3. Describe what you want, e.g. "Read this file, remove duplicate rows, then chart monthly totals as a bar chart."
4. Send the prompt and review the nodes it adds to the canvas.
5. Open any node it flagged as incomplete and fill in the missing setting before running the workflow.

## Example workflow

```text
Attach signups.csv → "Clean this data and show me signups per region as a bar chart" → AI Assistant creates Read CSV → Cleaning → Aggregation → Bar Chart
```

## Tips

- The more specific your prompt — real column names, the chart type, the model's target column — the less likely a node is left incomplete.
- Asking it to improve or extend an existing workflow keeps your current nodes; it only adds to the canvas unless replacing something is unavoidable, and it explains that in its response.
- This is a Pro-plan feature — the prompt panel is disabled on other plans.
- It can only use node types available on your current plan, the same catalog shown in the node library.
