---
title: "Predict"
description: "Apply a trained/evaluated model to a new table of rows."
section: "node-reference"
section_title: "Node Reference"
slug: "predict"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 80
node_type: "sourceTargetAnchor"
aliases:
  - "predict"
url: "/documentation/node-reference/predict/"
images:
  - "/static/assets/documentation/machine_learning/predict.webp"
last_updated: "2026-12-06"
---
# Predict

Apply a trained/evaluated model to a new table of rows.

**Category:** Machine Learning · **Ports:** Input and output (left + right ports)

![Screenshot of the Predict node](/static/assets/documentation/machine_learning/predict.webp)

## In plain terms

Once you're happy with the results in **Evaluation**, **Predict** is how you actually put the model to work: feed it a table of new rows — real customers, new transactions, whatever you're trying to predict for — and it fills in its best guess for each one.

This node needs **two** things connected: the trained model (from Evaluation) and the new table you want predictions for. The new table needs the same feature columns, with the same names, that the model was trained on — otherwise it won't know what to do with the data.

## When to use

Score fresh data after Evaluation.

## Inputs

**Two** inputs: Evaluation (model side) and a data table to score.

## Outputs

Predictions attached to the scored rows.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Class threshold | `classification_threshold` | number (0–1) | No | 0.5 | Cutoff used to turn predicted probabilities into a Yes/No class. Only used for classification models. |

## How to configure

1. Connect Evaluation and the new data table (two inputs).
2. Click **Apply prediction**.

## Example workflow

```text
Evaluation + Read CSV → Predict → Save File
```

## Tips

- New data should include the same feature columns used in training.
