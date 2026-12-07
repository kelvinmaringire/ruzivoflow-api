---
title: "Inspect"
description: "Read-only profile of your table: shape, types, missing values, and quality hints."
section: "node-reference"
section_title: "Node Reference"
slug: "inspect"
doc_type: "node"
category: "Data"
category_order: 10
order: 10
node_type: "sourceTargetAnchor"
aliases:
  - "inspect"
  - "data_profile"
url: "/documentation/node-reference/inspect/"
images:
  - "/static/assets/documentation/data/inspect.webp"
last_updated: "2026-12-06"
---
# Inspect

Read-only profile of your table: shape, types, missing values, and quality hints.

**Category:** Data · **Ports:** Input and output (left + right ports)

![Screenshot of the Inspect node](/static/assets/documentation/data/inspect.webp)

## In plain terms

Before you start cleaning or analyzing your data, it helps to know what you're actually working with. **Inspect** looks at your table and reports back useful facts — how many rows and columns it has, what type each column is (text, number, date...), how many values are missing, and other quality hints.

It doesn't change your data at all — it's purely a read-only checkup, like a doctor's exam before deciding on treatment.

## When to use

Before cleaning or modeling, understand what the data looks like without changing it.

## Inputs

One upstream table.

## Outputs

A profile summary (does not rewrite the table for downstream transforms).

## How to configure

1. Connect upstream data.
2. Click **Apply inspection** and review the report.

## Example workflow

```text
Read CSV → Inspect → Cleaning
```

## Tips

- Use Inspect early to spot missing values and odd types.
