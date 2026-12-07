---
title: "Feature Select"
description: "Choose the target and feature columns for modeling."
section: "node-reference"
section_title: "Node Reference"
slug: "feature-select"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 72
node_type: "sourceTargetAnchor"
aliases:
  - "feature_select"
  - "FeatureSelect"
url: "/documentation/node-reference/feature-select/"
images:
  - "/static/assets/documentation/machine_learning/feature_select.webp"
last_updated: "2026-12-06"
---
# Feature Select

Choose the target and feature columns for modeling.

**Category:** Machine Learning · **Ports:** Input and output (left + right ports)

![Screenshot of the Feature Select node](/static/assets/documentation/machine_learning/feature_select.webp)

## In plain terms

This step tells the model two things: what you want it to predict (the **target**), and which columns it's allowed to look at to make that prediction (the **features**).

For example, to predict whether a customer will cancel their subscription, the target is the "canceled" column, and features might be how long they've been a customer, how often they use the product, and their plan type. Leave out anything that's just an ID (like a customer number), and anything that could only be known **after** the outcome already happened — including those would let the model "cheat" during training but fail badly on real, future data.

## When to use

Tell the pipeline which column to predict and which columns to use as inputs.

## Inputs

Usually after Split Data (or a prepared table).

## Outputs

Schema choices for Preprocess and Train (this step does not transform values by itself).

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Target | `target_column` | string (column name) | Yes |  | The column you want to predict. |
| Task | `task_type` | string (auto, classification, or regression) | No | auto | What kind of prediction this is. |
| ID column | `id_column` | string (column name) | No | none | Optional identifier column carried through unchanged (not used as a feature). |
| Exclude columns | `exclude_columns` | array of strings (column names) | No | none | Columns to leave out of the feature set entirely. |
| Features | `feature_columns` | array of strings (column names) | No | all columns except target, ID, and excluded columns | Input columns for the model. |

## How to configure

1. Connect upstream split/prepared data.
2. Pick target, features, and task type.
3. Click **Apply feature select**.

## Example workflow

```text
Split Data → Feature Select → Preprocess
```

## Tips

- Statistical feature filtering can also appear under **Preprocess**—Feature Select is mainly schema choice.
