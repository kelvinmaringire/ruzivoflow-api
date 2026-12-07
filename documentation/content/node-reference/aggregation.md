---
title: "Aggregation"
description: "Group rows and summarize them (totals, counts, averages) with optional pivot."
section: "node-reference"
section_title: "Node Reference"
slug: "aggregation"
doc_type: "node"
category: "Data"
category_order: 10
order: 22
node_type: "sourceTargetAnchor"
aliases:
  - "aggregation"
url: "/documentation/node-reference/aggregation/"
images:
  - "/static/assets/documentation/data/aggregation.webp"
last_updated: "2026-12-06"
---
# Aggregation

Group rows and summarize them (totals, counts, averages) with optional pivot.

**Category:** Data · **Ports:** Input and output (left + right ports)

![Screenshot of the Aggregation node](/static/assets/documentation/data/aggregation.webp)

## In plain terms

Think of this like Excel's "Group and Summarize" feature or a Google Sheets Pivot Table: instead of looking at every single row, **Aggregation** groups rows that share something in common (like the same region or the same month) and calculates one summary value per group — a total, an average, a count, and so on.

For example, instead of a giant list of every individual sale, you could get one row per region showing total sales and number of orders. This is usually the step right before a chart, since summarized numbers are much easier to visualize than thousands of raw rows.

## When to use

You need summaries such as sales by region or counts by category before a chart or export.

## Inputs

One upstream table.

## Outputs

A summarized table (and optional sort/limit).

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Mode | `pivot_mode` | boolean | No | false (group-by summary) | Toggles between a group-by summary and a spreadsheet-style pivot table. |
| Group by | `group_by` | array of strings (column names) | No | no grouping — one overall summary row | Columns that define each group. Used in group-by mode. |
| Summaries | `aggregation_rules` | array of {column, operation, output_column} objects | Yes |  | What to compute per group. `operation` is one of sum, mean, median, min, max, count, nunique, std, var, first, or last. |
| Pivot rows | `pivot_rows` | array of strings (column names) | No | none — only used in pivot mode | Columns placed on the pivot table's rows. |
| Pivot columns | `pivot_columns` | array of strings (column names) | No | none — only used in pivot mode | Columns spread across the pivot table's columns. |
| Pivot values | `pivot_values` | array of strings (column names) | No | none — only used in pivot mode | Numeric columns summarized inside the pivot table. |
| Pivot summary | `pivot_aggfunc` | string (sum, mean, and similar) | No | none — only used in pivot mode | How pivot values are summarized. |
| Filter result | `post_aggregation_filter` | string (expression) | No | no filter | Optional expression to filter the summarized result, evaluated on the output columns. |
| Sort by | `sort_column` | string (column name) | No | no sorting | Column to sort the result by. |
| Sort direction | `sort_descending` | boolean | No | false (ascending) | Sorts largest-to-smallest when enabled. |
| Limit rows | `limit_rows` | integer | No | no limit | Keep only the top N rows after sorting. |
| Calculated columns | `custom_expressions` | array of {output_column, expression} objects | No | none | Extra columns computed from an expression after summarizing. |
| Time bucket column | `time_bucket_column` | string (column name) | No | none — no time bucketing | A date/time column to group by day, week, or month before summarizing. |
| Time bucket size | `time_bucket` | string (day, week, or month) | No | none | How the time bucket column is rounded when time bucketing is used. |

## How to configure

1. Connect a table with the columns you care about.
2. Choose group-by fields and summary rules (or pivot mode).
3. Click **Apply aggregation**.

## Example workflow

```text
Read CSV → Aggregation → Bar Chart
```

## Tips

- Keep charts readable: summarize before charting large raw tables.
