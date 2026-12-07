---
title: "Feature Rank"
description: "Show which features mattered most to the trained model."
section: "node-reference"
section_title: "Node Reference"
slug: "feature-rank"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 84
node_type: "targetAnchor"
aliases:
  - "feature_rank"
  - "FeatureRank"
url: "/documentation/node-reference/feature-rank/"
images:
  - "/static/assets/documentation/machine_learning/feature_rank.webp"
last_updated: "2026-12-06"
---
# Feature Rank

Show which features mattered most to the trained model.

**Category:** Machine Learning · **Ports:** Input only (left-side port)

![Screenshot of the Feature Rank node](/static/assets/documentation/machine_learning/feature_rank.webp)

## In plain terms

Not every column matters equally to a model's predictions — some barely move the needle, while others are doing most of the work. **Feature Rank** draws a simple chart showing which columns had the biggest impact on what the model learned.

This is useful two ways: it helps you understand *why* the model predicts what it predicts (e.g. "turns out monthly usage matters far more than signup date"), and it can guide you back to **Feature Select** to drop low-impact columns and simplify the model next time.

## When to use

After training/evaluation, explain importance visually.

## Inputs

Connect from Train or Evaluation as required by the panel.

## Outputs

An importance chart in the panel.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Importance type | `importance_type` | string (gain, split, cover, or auto) | No | auto | Which measure of feature importance to show. |
| Top features | `top_n` | integer | No | 25 | How many top features to display. |
| Hide zero-importance | `ignore_zero` | boolean | No | false | Hides features that had no measurable effect on the model. |
| Decimal precision | `precision` | integer | No | a sensible default | How many decimal places importance scores are rounded to. |

## How to configure

1. Connect the model side of your ML chain.
2. Click **Apply feature rank**.

## Example workflow

```text
Train → Feature Rank
```

## Tips

- Use alongside Feature Select to decide what to keep next time.
