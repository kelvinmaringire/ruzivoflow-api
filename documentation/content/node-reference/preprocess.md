---
title: "Preprocess"
description: "Encode and scale features so models can train cleanly."
section: "node-reference"
section_title: "Node Reference"
slug: "preprocess"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 74
node_type: "sourceTargetAnchor"
aliases:
  - "preprocess"
url: "/documentation/node-reference/preprocess/"
images:
  - "/static/assets/documentation/machine_learning/preprocess.webp"
last_updated: "2026-12-06"
---
# Preprocess

Encode and scale features so models can train cleanly.

**Category:** Machine Learning · **Ports:** Input and output (left + right ports)

![Screenshot of the Preprocess node](/static/assets/documentation/machine_learning/preprocess.webp)

## In plain terms

Machine learning models only understand numbers — not raw text, and not columns on wildly different scales. **Preprocess** translates your data into a format the model can use.

**Scaling** puts numeric columns on a similar footing, so a column like "income" (0–200,000) doesn't unfairly outweigh a column like "age" (0–100) just because its numbers are bigger.

**Encoding** turns category text like "Red", "Blue", "Green" into numbers the model can work with. You can also have this step automatically drop columns that barely change from row to row, since those rarely help the model learn anything.

## When to use

After Feature Select, prepare numeric/categorical columns for LightGBM training.

## Inputs

Feature-selected / split data.

## Outputs

Preprocessed features for Train.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Scaling | `numeric_scaler` | string (none, standard, robust, or minmax) | No | none | Optional scaling applied to numeric columns. |
| Encoding | `categorical_encoder` | string (none, onehot, ordinal, or label) | No | none | How categories become model-ready values, by default. |
| Per-column encoding | `categorical_encoders` | object ({columnName: encoding}) | No | none — uses the default Encoding for every column | Overrides the default encoding for specific columns. |
| Encode target | `encode_target` | boolean | No | false | Whether the target column is also encoded (for classification labels). |
| Drop constant columns | `drop_constant` | boolean | No | false | Removes columns that barely vary across rows. |
| Variance threshold | `variance_threshold` | number | No | a small default | How little variation counts as "constant". Only used when Drop constant columns is on. |
| Feature selection | `selection_method` | string (none, select_k_best, or select_percentile) | No | none | Optional statistical filtering to automatically keep only the strongest features. |
| Number to keep | `k` | integer | No | none | How many top features to keep. Only used when Feature selection is select_k_best. |
| Percentile to keep | `percentile` | number (0–100) | No | none | What percentage of top features to keep. Only used when Feature selection is select_percentile. |
| Scoring function | `score_func` | string (f_classif, mutual_info_classif, f_regression, or mutual_info_regression) | No | a sensible default for the task | The statistical test used to rank features. |
| Random seed | `random_state` | integer | No | none | Fixes randomness for the mutual-info scoring functions. |

## How to configure

1. Connect Feature Select (or compatible upstream).
2. Choose preprocess options.
3. Click **Apply preprocess**.

## Example workflow

```text
Feature Select → Preprocess → Train
```

## Tips

- Keep preprocess settings consistent between train and later prediction paths.
