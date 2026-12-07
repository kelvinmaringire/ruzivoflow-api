---
title: "Cleaning"
description: "Fix common data-quality issues: duplicates, missing values, text cleanup, outliers, and more."
section: "node-reference"
section_title: "Node Reference"
slug: "cleaning"
doc_type: "node"
category: "Data"
category_order: 10
order: 16
node_type: "sourceTargetAnchor"
aliases:
  - "cleaning"
url: "/documentation/node-reference/cleaning/"
images:
  - "/static/assets/documentation/data/cleaning.webp"
last_updated: "2026-12-06"
---
# Cleaning

Fix common data-quality issues: duplicates, missing values, text cleanup, outliers, and more.

**Category:** Data · **Ports:** Input and output (left + right ports)

![Screenshot of the Cleaning node](/static/assets/documentation/data/cleaning.webp)

## In plain terms

Real-world data is rarely perfect — duplicate rows, blank cells, inconsistent capitalization, typos, and extreme values are all common. **Cleaning** is a guided toolbox for fixing the most common of these problems before you analyze or model your data, so you're not building conclusions on messy foundations.

Each cleaning option is its own switch you can turn on independently — remove exact duplicate rows, fill in or drop missing values, tidy up messy text, standardize column names, handle extreme outlier values, replace specific values with something else, or flag/remove rows that fail simple validity checks.

## When to use

The table is messy and you want a guided cleaning pass before analysis or ML.

## Inputs

One upstream table.

## Outputs

A cleaned table ready for the next step.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Cleaning steps | `cleaning_pipeline` | array of step objects (duplicates, missing_values, text_clean, column_names, outliers, value_mapping, validation) | No | no steps enabled — table passes through unchanged | The ordered set of cleaning options you enable in the panel: remove duplicates, handle missing values, clean text, standardize column names, handle outliers, map/replace values, or validate rows. Steps run in the order you arrange them in the panel — see the step reference below for each one's options. |

## Step reference

Each step is enabled independently and runs in panel order.

| Name | Key | Description |
| --- | --- | --- |
| Remove duplicates | `duplicates` | `mode: "all"` (default) drops rows that are exact duplicates across every column, keeping the first occurrence. `mode: "subset"` drops duplicates using only the columns you list in `subset_columns`, still keeping the first occurrence. |
| Handle missing values | `missing_values` | `strategy` is one of `drop_rows` (remove any row with a null), `drop_columns` (remove columns whose null fraction exceeds `drop_columns_max_null_fraction`, default 0.5), `fill_mean`/`fill_median` (numeric columns only), `fill_mode` (all columns), `fill_constant` (fills with `fill_constant_value`, numeric columns get it parsed as a number when possible), `ffill` (forward-fill from the previous row), or `bfill` (backward-fill from the next row). |
| Clean text | `text_clean` | Applies to the `columns` you list, or every text-like column if left empty. Options: `trim_whitespace` (strip leading/trailing spaces), `case_normalization` (`none`, `lower`, or `upper`), `remove_special_characters` (strip anything that isn't a letter, digit, or space), and `standardize_spacing` (collapse repeated spaces into one). |
| Standardize column names | `column_names` | `style: "snake_case"` (the only supported style) lowercases every header and converts it to snake_case, adding a numeric suffix if two columns would otherwise collide. |
| Handle outliers | `outliers` | Applies to the `columns` you list, or every numeric column if left empty. `mode: "remove_iqr"` (default) drops rows outside the IQR fences (`iqr_multiplier`, default 1.5 — the standard box-plot rule). `mode: "winsorize_iqr"` caps values at those fences instead of dropping rows. `mode: "z_flag"` doesn't remove anything — it adds a `_cleaning_outlier_zscore` column flagging rows whose z-score magnitude exceeds `z_threshold` (default 3). |
| Map / replace values | `value_mapping` | A list of `{column, from, to}` mappings. Leave `column` empty to apply the mapping to every text-like column. `from` accepts one or more source values (comma/semicolon/newline-separated, or an array) matched case-insensitively after trimming. `to` is parsed as null, true/false, or a number when it unambiguously looks like one, otherwise kept as text. |
| Validate rows | `validation` | A list of rules, each `{column, rule_type, ...}`. `rule_type` is one of `between` (`min`/`max`, numeric range), `contains` (substring match via `value`), `gt`, or `gte` (numeric, via `value`). `invalid_action` controls what happens to rows that fail any rule: `drop` (default, removes them), `flag` (keeps all rows and adds a `_validation_invalid` boolean column), or `error_output` (keeps only valid rows in the table and reports the invalid rows/count separately). |

## How to configure

1. Connect upstream data.
2. Enable the cleaning steps you need.
3. Click **Apply cleaning**.

## Example workflow

```text
Read Excel → Cleaning → Aggregation
```

## Tips

- Apply and spot-check the preview after each major change.
