---
title: "Condition Router"
description: "Branch the workflow Yes / No based on a column rule."
section: "node-reference"
section_title: "Node Reference"
slug: "condition-router"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 106
node_type: "sourceTargetAnchor"
aliases:
  - "condition_router"
  - "ConditionRouter"
url: "/documentation/node-reference/condition-router/"
images:
  - "/static/assets/documentation/miscellaneous/condition_router.webp"
last_updated: "2026-12-06"
---
# Condition Router

Branch the workflow Yes / No based on a column rule.

**Category:** Miscellaneous · **Ports:** Input and output (left + right ports)

![Screenshot of the Condition Router node](/static/assets/documentation/miscellaneous/condition_router.webp)

## In plain terms

This node acts like a fork in the road for your workflow: it checks one column against a rule you set, and sends the data down one of two different paths depending on whether the rule is true ("Yes") or false ("No"). For example: "if average score is above 80, go this way — otherwise, go that way."

This lets a single workflow handle two different outcomes automatically, instead of you having to manually decide and re-run things for each case.

## When to use

Send data one path when a condition passes (for example average score above a cut-off), otherwise another path.

## Inputs

One upstream table.

## Outputs

Two outgoing paths (Yes and No) for downstream nodes.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Column | `column` | string (column name) | Yes |  | Which column to evaluate. |
| Combine rows as | `aggregate` | string (first, any, all, mean, min, max, or sum) | No | first | When the table has multiple rows, how they're reduced to one value before comparing. |
| Comparison | `operator` | string (eq, ne, gt, gte, lt, lte, or contains) | No | eq | How the column value is compared against the threshold. |
| Compare against | `threshold` | string | Yes |  | The value used for the Yes/No decision. |
| Yes path | `true_branch` | array of strings (downstream node IDs) | No | none connected | Which downstream nodes run when the condition is true. |
| No path | `false_branch` | array of strings (downstream node IDs) | No | none connected | Which downstream nodes run when the condition is false. |

## How to configure

1. Connect upstream data.
2. Pick a column and comparison.
3. Connect different nodes to the Yes and No paths, then **Apply condition**.

## Example workflow

```text
Aggregation → Condition Router → Save File (yes) / Filter (no)
```

## Tips

- A downstream node should not sit on both Yes and No paths at once.
