---
title: "Merge"
description: "Join two tables on matching keys (like a spreadsheet VLOOKUP or SQL join)."
section: "node-reference"
section_title: "Node Reference"
slug: "merge"
doc_type: "node"
category: "Data"
category_order: 10
order: 14
node_type: "sourceTargetAnchor"
aliases:
  - "merge"
  - "join"
url: "/documentation/node-reference/merge/"
images:
  - "/static/assets/documentation/data/merge.webp"
last_updated: "2026-12-06"
---
# Merge

Join two tables on matching keys (like a spreadsheet VLOOKUP or SQL join).

**Category:** Data · **Ports:** Input and output (left + right ports)

![Screenshot of the Merge node](/static/assets/documentation/data/merge.webp)

## In plain terms

**Merge** combines two separate tables into one, matching rows between them using a shared piece of information — like matching an "Orders" table to a "Customers" table using a customer ID that appears in both. This is the same idea as Excel's VLOOKUP/XLOOKUP, or a JOIN in a database.

The **Join type** controls what happens to rows that don't have a match on the other side: keep only rows that matched on both sides (inner), keep everything from one table and fill in blanks where there's no match (left/right), or keep everything from both (outer).

## When to use

You have two related tables—for example orders and customers—and need one combined table.

## Inputs

**Two** upstream tables (connect both left inputs).

## Outputs

One joined table based on your key columns and join type.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Join type | `how` | string (inner, left, right, or outer) | No | inner | How to match rows between the two tables. |
| Join keys | `join_keys` | {left: array of strings, right: array of strings} | Yes |  | Paired key columns from the first (left) and second (right) table. |
| Column conflicts | `conflict_resolution` | string (suffix, drop_right, drop_left, or manual) | No | suffix | How to handle columns that exist in both tables with the same name. |
| Suffixes | `suffixes` | [leftSuffix: string, rightSuffix: string] | No | ['_x', '_y'] | Text appended to conflicting column names when Column conflicts is set to suffix. |
| Keep all columns | `keep_all_columns` | boolean | No | true | When off, only the columns you pick in Output columns are kept. |
| Output columns | `output_columns` | array of strings (column names) | No | all columns | Which columns to keep in the result. Only used when Keep all columns is off. |
| Allow many-to-many | `allow_many_to_many` | boolean | No | false | Safety check — turn on only if you expect duplicate keys on both sides. |
| Manual renames | `manual_renames` | object ({columnName: newName}) | No | none | Custom names for conflicting columns. Only used when Column conflicts is set to manual. |

## How to configure

1. Connect exactly two upstream nodes into Merge.
2. Pick join keys and join type.
3. Click **Apply join** (you can dry-run first when available).

## Example workflow

```text
Read CSV + Read CSV → Merge → Save File
```

## Tips

- Keys must line up in meaning (same IDs or codes).
- For messy text matches, use **Fuzzy Join** instead.
