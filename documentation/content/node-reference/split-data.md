---
title: "Split Data"
description: "Split a table into train and test sets for modeling."
section: "node-reference"
section_title: "Node Reference"
slug: "split-data"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 70
node_type: "sourceTargetAnchor"
aliases:
  - "split_data"
  - "SplitData"
url: "/documentation/node-reference/split-data/"
images:
  - "/static/assets/documentation/machine_learning/split_data.webp"
last_updated: "2026-12-06"
---
# Split Data

Split a table into train and test sets for modeling.

**Category:** Machine Learning · **Ports:** Input and output (left + right ports)

![Screenshot of the Split Data node](/static/assets/documentation/machine_learning/split_data.webp)

## In plain terms

Before trusting a machine learning model, you need to check whether it actually learned a useful pattern — or just memorized the exact examples you showed it. **Split Data** solves this by dividing your table into two separate piles: a **training set** the model learns from, and a **test set** that stays hidden from the model until it's time to check its answers.

It's like studying for an exam with practice questions (training), then sitting a real exam with different questions (testing) to see how well you actually understood the material — not just memorized the practice answers.

The **Balanced split** option makes sure both piles keep a similar mix of categories. For example, if 30% of your rows are "fraud" and 70% are "not fraud", a balanced split keeps roughly that same 30/70 mix in both the training and test piles, instead of accidentally putting most of the fraud cases into just one of them.

## When to use

Before training so you can evaluate on held-out rows.

## Inputs

One upstream labeled table.

## Outputs

Train/test partitions for Preprocess and Train.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Test size | `test_size` | number (fraction, percent, or row count) | No | 0.2 (20%) | Share of rows reserved for testing. |
| Train size | `train_size` | number | No | remaining rows after Test size | Optional explicit training share, instead of using the remainder. |
| Random seed | `random_state` | integer | No | 42 | Fixes the randomness so the same split can be reproduced. |
| Shuffle | `shuffle` | boolean | No | true | Whether rows are shuffled before splitting. |
| Balanced split | `stratify_mode` | string (auto, none, or column) | No | auto | Keeps class balance between train/test sets — automatically, off, or based on a chosen column. |
| Task | `task_type` | string (auto, classification, or regression) | No | auto | Helps decide how balancing works. |
| Balance column | `stratify_column` | string (column name) | No | none | Column used to keep class balance. Only used when Balanced split is set to column. |

## How to configure

1. Connect a prepared table.
2. Choose split options.
3. Click **Apply split**.

## Example workflow

```text
Read CSV → Split Data → Feature Select → Preprocess → Train
```

## Tips

- Clean obvious data issues before splitting.
