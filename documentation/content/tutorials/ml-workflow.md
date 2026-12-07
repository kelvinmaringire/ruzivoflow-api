---
title: "Machine Learning Workflow"
description: "Split data, preprocess, train LightGBM, evaluate, then predict on new data and rank features — the same shape as the reference workflow this page is built from."
section: "tutorials"
section_title: "Tutorials"
slug: "ml-workflow"
order: 4
doc_type: "tutorial"
url: "/documentation/tutorials/ml-workflow/"
workflow: "Read JSON → Split Data → Feature Select → Preprocess → Train → Evaluation → Predict / Feature Rank"
images:
  - "/static/assets/documentation/tutorials/machine_learning_workflow.webp"
last_updated: "2026-12-06"
---
# Machine Learning Workflow

Split data, preprocess, train LightGBM, evaluate, then predict on new data and rank features — the same shape as the reference workflow this page is built from.

**Example workflow:** `Read JSON → Split Data → Feature Select → Preprocess → Train → Evaluation → Predict / Feature Rank`

![Screenshot of Machine Learning Workflow](/static/assets/documentation/tutorials/machine_learning_workflow.webp)

## Supervised learning path

1. Load a labeled table with **Read JSON** (or CSV/Excel) and Apply.
2. **Split Data** into train/test, then **Apply split**.
3. **Feature Select** to choose the target and features, then Apply.
4. **Preprocess** to encode/scale features, then Apply.
5. **Train** a LightGBM model, then Apply.
6. **Evaluation** on the held-out test set — review accuracy/precision/recall before trusting the model further.
7. Connect **Evaluation** into **Predict**, and a **separate Read JSON** loaded with new, unlabeled rows into Predict's other input, then Apply.
8. Also connect **Evaluation** into **Feature Rank** to see which columns the model actually relied on.

## Why branch from Evaluation, not Train

> **Tip:** Feed both Predict and Feature Rank from Evaluation instead of Train directly. Both nodes accept either as their model source, so it costs nothing — but going through Evaluation means you've actually confirmed the model is good enough to trust before you rely on it anywhere else, rather than skipping straight from a freshly-trained model to production use.

## Predict needs genuinely new data

> **Note:** Give Predict its own upstream Read node with a fresh file, not the same Split Data output Train already used. Split Data's test rows already have the real answer in them (that's what Evaluation just scored against), so re-predicting them proves nothing — Predict is for rows where you don't yet know the outcome.

## Different problem: Clustering

Clustering is a separate, unsupervised technique — use it instead of this whole chain when you have no target/label column and just want to group similar rows. Connect **Cleaning** (and optionally **Preprocess**) into **Clustering**, choose an algorithm, and **Apply clustering**.

## Nodes used

- [Split Data](/documentation/node-reference/split-data/)
- [Feature Select](/documentation/node-reference/feature-select/)
- [Preprocess](/documentation/node-reference/preprocess/)
- [Train](/documentation/node-reference/train/)
- [Evaluation](/documentation/node-reference/evaluation/)
- [Predict](/documentation/node-reference/predict/)
- [Feature Rank](/documentation/node-reference/feature-rank/)
- [Clustering](/documentation/node-reference/clustering/)
