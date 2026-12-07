---
title: "Filter"
description: "Keep only the rows that match your conditions."
section: "node-reference"
section_title: "Node Reference"
slug: "filter"
doc_type: "node"
category: "Data"
category_order: 10
order: 20
node_type: "sourceTargetAnchor"
aliases:
  - "filter"
url: "/documentation/node-reference/filter/"
images:
  - "/static/assets/documentation/data/filter.webp"
last_updated: "2026-12-06"
---
# Filter

Keep only the rows that match your conditions.

**Category:** Data · **Ports:** Input and output (left + right ports)

![Screenshot of the Filter node](/static/assets/documentation/data/filter.webp)

## In plain terms

**Filter** works like the row-filtering feature in Excel or Google Sheets: it looks at each row and only keeps the ones that match rules you set, hiding everything else. For example, you could keep only rows where "Region" equals "East", or only orders where "Amount" is greater than 100.

You can stack multiple conditions together — when you do, a row has to pass **all** of them (this is called an "AND" filter) to make it through.

## When to use

You want to narrow a table—for example region = East, or amount greater than 100.

## Inputs

One upstream table with column names available.

## Outputs

A filtered table preview for the next node.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Conditions | `filter_pipeline` | array of {column, operator, value} objects | No | no conditions — all rows pass through | One or more rules combined with AND. `operator` is one of `eq` (equals), `ne` (not equals), `gte`/`lte` (greater/less than or equal), `contains`, `starts_with`, or `ends_with`. See the operator reference below for how each one compares values. |

## Operator reference

How each operator value compares the column against your condition value.

| Name | Key | Description |
| --- | --- | --- |
| Equals | `eq` | Matches by column type: booleans accept `true`/`false`/`1`/`0`/`yes`/`no`; numeric columns compare numerically (small float differences are tolerated); date columns parse the value as a date; everything else is a case-sensitive text match after trimming. Leave the value empty to match blank/null cells. |
| Not equals | `ne` | The exact inverse of `eq` — keeps every row that does **not** match. |
| Greater than or equal | `gte / gt` | Numeric comparison when the column and value are both numbers, otherwise a date comparison, otherwise a text comparison. `gt` is currently accepted as an alias but behaves the same as `gte` (inclusive) — there is no strict greater-than yet. |
| Less than or equal | `lte / lt` | Same fallback order as `gte` (numeric, then date, then text). `lt` is accepted as an alias but behaves the same as `lte` (inclusive) — there is no strict less-than yet. |
| Contains | `contains` | Case-insensitive substring match. An empty value matches every row. |
| Starts with | `starts_with` | Case-insensitive prefix match. An empty value matches every row. |
| Ends with | `ends_with` | Case-insensitive suffix match. An empty value matches every row. |

## How to configure

1. Connect upstream data and open Filter.
2. Add conditions using the column dropdowns.
3. Click **Apply filter**.

## Example workflow

```text
Read CSV → Filter → Save File
```

## Tips

- If columns are missing from the list, Apply the upstream node first.
