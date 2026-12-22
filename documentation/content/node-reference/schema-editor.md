---
title: "Schema Editor"
description: "Rename, drop, reorder, cast, sort, or calculate columns."
section: "node-reference"
section_title: "Node Reference"
slug: "schema-editor"
doc_type: "node"
category: "Data"
category_order: 10
order: 18
node_type: "sourceTargetAnchor"
aliases:
  - "schema_editor"
url: "/documentation/node-reference/schema-editor/"
images:
  - "/static/assets/documentation/data/schema_editor.webp"
last_updated: "2026-12-06"
---
# Schema Editor

Rename, drop, reorder, cast, sort, or calculate columns.

**Category:** Data · **Ports:** Input and output (left + right ports)

![Screenshot of the Schema Editor node](/static/assets/documentation/data/schema_editor.webp)

## In plain terms

Think of this as the toolbox for reshaping the **structure** of your table — as opposed to **Cleaning**, which fixes messy values. Here you can rename confusing column headers, remove columns you don't need, duplicate a column to experiment on a copy, change a column's type (like turning text "42" into an actual number), reorder columns, sort rows, rank rows, or build a new column from a formula.

A simple example: you might rename "cust_nm" to "Customer Name", drop an internal ID column nobody needs to see, and add a calculated "Total = Price × Quantity" column — all in this one step.

## When to use

You need structural column changes—separate from Cleaning, which focuses on messy values.

## Inputs

One upstream table.

## Outputs

A table with the updated column layout.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Column operations | `schema_pipeline` | array of step objects (add_rows, rename, drop, duplicate, dtypes, reorder, sort, rank, calculate) | No | no steps — table passes through unchanged | The ordered list of column operations you build in the panel. Each step has its own enabled toggle and settings: rename columns, drop columns, duplicate a column, type in new rows, change types, reorder columns, sort rows, rank rows, or add a calculated column. Regardless of the order you arrange them in the panel, steps always **run** in the fixed order below. |

## Step reference

Execution order is always: add rows → rename → drop → duplicate → dtypes → reorder → sort → rank → calculate.

| Name | Key | Description |
| --- | --- | --- |
| 1. Add rows | `add_rows` | Up to 200 typed rows (`rows`: objects of input column name to value text), appended below the input's rows before every other step. Each value is converted to the column's type; one that does not fit is an error. A blank field is an empty value and an all-blank row is ignored. Dates are `YYYY-MM-DD`. |
| 2. Rename | `rename` | One or more `{from, to}` pairs. A non-strict step silently skips a `from` column that no longer exists; a strict step raises an error instead. Renaming to a name that already exists (or reusing the same target twice) always raises an error. |
| 3. Drop or keep | `drop` | A list of column names, and a `mode`: `drop` (default) removes them; `keep` removes every other column, keeping the original column order. Names are the ones left after Rename. Non-strict ignores names that are already missing (keep still errors if none of them exist); strict raises an error if any listed column is not found. |
| 4. Duplicate | `duplicate` | One or more `{column, new_name}` pairs. Copies an existing column's values into a new column. Raises an error if `new_name` already exists or is reused across duplicates in the same step. |
| 5. Change types (cast) | `dtypes` | A list of `{column, target_type}` overrides. `target_type` is one of `int64`, `float64`, `boolean`, `date`, `datetime`, `category`, `object` (also accepts `json`/`list`), or `string`. Values that fail to convert become null rather than blocking the step. |
| 6. Reorder | `reorder` | A `column_order` list. Listed columns move to the front in that order; every other column keeps its existing relative order after them. A strict step instead restricts the table to exactly the listed columns. |
| 7. Sort | `sort` | One or more `{column, ascending}` sort keys (applied together, like a multi-column sort), plus an optional row limit to keep only the top N rows afterward. Sorting is stable by default, so rows with equal keys keep their original relative order. |
| 8. Rank | `rank` | One or more `{column, output_column, method, partition_by}` rank specs. `method` is one of `dense` (default), `min`, `max`, `average`, or `first`. `partition_by` optionally ranks within groups (e.g. rank per region) instead of across the whole table. The new column defaults to `rank_<column>` if `output_column` is omitted. |
| 9. Calculate | `calculate` | One or more `{output_column, expression}` formulas over existing columns, using `+ - * / // % **` and text/number literals only — no function calls, imports, or attribute access are allowed. Use `+` with a quoted string to concatenate text columns; otherwise `+` etc. do numeric math. Fails if `output_column` already exists. |

## How to configure

1. Connect upstream data.
2. Add the column operations you need.
3. Click **Apply schema**.

## Example workflow

```text
Read CSV → Schema Editor → Filter
```

## Tips

- Do Cleaning for dirty values; Schema Editor for column structure.
