---
title: "Evaluation"
description: "Score the trained model on holdout data."
section: "node-reference"
section_title: "Node Reference"
slug: "evaluation"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 78
node_type: "sourceTargetAnchor"
aliases:
  - "evaluation"
url: "/documentation/node-reference/evaluation/"
images:
  - "/static/assets/documentation/machine_learning/evaluation.webp"
last_updated: "2026-12-06"
---
# Evaluation

Score the trained model on holdout data.

**Category:** Machine Learning · **Ports:** Input and output (left + right ports)

![Screenshot of the Evaluation node](/static/assets/documentation/machine_learning/evaluation.webp)

## In plain terms

Now that the model is trained, **Evaluation** checks its homework: it runs the model on the test rows that were held back in **Split Data** — rows the model never learned from — and compares its predictions to the real answers. This estimates how well the model will perform on new, real-world data.

Common scores: **Accuracy** is the percent of predictions that were exactly right. **Precision**, **Recall**, and **F1** measure how well the model catches the positive cases without too many false alarms. **RMSE**/**MAE** (for regression) show, on average, how far off the predicted numbers were from the real ones. There's no universal "good" score — it depends on your data and goal — but this is where you decide whether the model is ready to use.

## When to use

After Train—check accuracy, F1, RMSE, or related metrics on unseen rows.

## Inputs

Trained model path / evaluation inputs from the ML chain.

## Outputs

Metrics and charts in the panel; can feed **Predict** or **Feature Rank**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Averaging method | `average` | string (weighted, macro, or micro) | No | weighted | How per-class metrics are combined into one score for multi-class classification. |
| Threshold source | `threshold_node_item_id` | integer (node reference) | No | none | Optional link to a Threshold Tuner node for choosing the classification cutoff. |
| Class threshold | `classification_threshold` | number (0–1) | No | 0.5 | Cutoff used to turn predicted probabilities into a Yes/No class. Only used for classification. |

## How to configure

1. Connect after Train (and split test data as required by the panel).
2. Click **Apply evaluation**.
3. Read metrics before predicting on new data.

## Example workflow

```text
Train → Evaluation → Predict
```

## Tips

- Weak metrics usually mean better features or cleaning upstream—not more Export buttons.
