---
title: "Train"
description: "Train a LightGBM classifier or regressor."
section: "node-reference"
section_title: "Node Reference"
slug: "train"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 76
node_type: "sourceTargetAnchor"
aliases:
  - "train"
url: "/documentation/node-reference/train/"
images:
  - "/static/assets/documentation/machine_learning/train.webp"
last_updated: "2026-12-06"
---
# Train

Train a LightGBM classifier or regressor.

**Category:** Machine Learning · **Ports:** Input and output (left + right ports)

![Screenshot of the Train node](/static/assets/documentation/machine_learning/train.webp)

## In plain terms

This is where the actual learning happens. **Train** studies your training rows — the features plus their known correct answers — and builds a model: a set of rules for predicting the target column on data it hasn't seen before. It uses an algorithm called LightGBM, which builds many small decision trees (flowcharts of yes/no questions) and blends their opinions into one prediction.

Choose **Classification** to predict a category (e.g. "will churn" vs. "won't churn"), or **Regression** to predict a number (e.g. a sales amount or price). Most of the other settings control a trade-off between learning carefully and learning quickly — the defaults are a good starting point, and you'll normally only tweak them after seeing weak results in **Evaluation**.

## When to use

Core modeling step after split and preprocess.

## Inputs

Preprocessed training data.

## Outputs

A trained model plus learning charts/metrics in the panel.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Task | `task_type` | string (classification or regression) | Yes |  | What kind of model to train. |
| Target | `target_column` | string (column name) | No | inherited from Feature Select | The column being predicted, if not already set upstream. |
| Random seed | `random_state` | integer | No | 42 | Fixes randomness so training can be reproduced. |
| Early stopping | `use_early_stopping` | boolean | No | false | Stops training early once the model stops improving. |
| Early stopping rounds | `early_stopping_rounds` | integer | No | a sensible default | How many rounds without improvement before stopping. Only used when Early stopping is on. |
| Class weight | `class_weight` | string (e.g. balanced) | No | none | Optional setting to compensate for imbalanced classes. Only used for classification. |
| Number of trees | `n_estimators` | integer | No | 100 | How many boosting rounds/trees the model builds. |
| Learning rate | `learning_rate` | number | No | 0.1 | How much each tree corrects the previous ones — lower is slower but often more accurate. |
| Max tree depth | `max_depth` | integer | No | -1 (no limit) | Maximum depth of each tree. |
| Number of leaves | `num_leaves` | integer | No | 31 | Maximum leaves per tree — controls model complexity. |
| Min samples per leaf | `min_child_samples` | integer | No | 20 | Minimum data points required in a leaf, to avoid overfitting on tiny groups. |
| Row sampling | `subsample` | number (0–1) | No | 1.0 (all rows) | Fraction of rows randomly used per boosting round. |
| Column sampling | `colsample_bytree` | number (0–1) | No | 1.0 (all columns) | Fraction of columns randomly used per tree. |

## How to configure

1. Connect Preprocess.
2. Confirm task and options.
3. Click **Apply training**.

## Example workflow

```text
Preprocess → Train → Evaluation
```

## Tips

- Start with defaults, then adjust if metrics look weak.
