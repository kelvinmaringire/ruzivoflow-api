---
title: "Clustering"
description: "Group similar rows without labels (K-Means, DBSCAN, hierarchical, or BIRCH)."
section: "node-reference"
section_title: "Node Reference"
slug: "clustering"
doc_type: "node"
category: "Machine Learning"
category_order: 30
order: 82
node_type: "sourceTargetAnchor"
aliases:
  - "clustering"
url: "/documentation/node-reference/clustering/"
images:
  - "/static/assets/documentation/machine_learning/clustering.webp"
last_updated: "2026-12-06"
---
# Clustering

Group similar rows without labels (K-Means, DBSCAN, hierarchical, or BIRCH).

**Category:** Machine Learning · **Ports:** Input and output (left + right ports)

![Screenshot of the Clustering node](/static/assets/documentation/machine_learning/clustering.webp)

## In plain terms

Unlike **Train**, Clustering doesn't need you to already know the "right answer" for each row — there's no target column to predict. Instead, it looks at your rows and automatically groups similar ones together based on their feature values, discovering natural segments in your data on its own.

A typical use is discovering customer segments (e.g. "frequent big spenders" vs. "occasional bargain shoppers") without deciding those groups in advance. Pick an algorithm — **K-Means** (fast, but you choose how many groups to look for), **DBSCAN** (finds groups of any shape and can flag outliers that don't fit any group), **Agglomerative** (builds a tree of nested groupings), or **BIRCH** (fast on very large tables) — and the node adds a new column labeling which cluster each row belongs to.

## When to use

You want segments or clusters—customers, products, behaviors—without a target column.

## Inputs

Preferably after **Cleaning** (and optionally **Preprocess**) so numeric features are ready.

## Outputs

Cluster labels plus optional PCA-style visual in the panel.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Algorithm | `algorithm` | string (kmeans, dbscan, agglomerative, or birch) | Yes |  | Which clustering method to use. |
| Scale features | `scale_features` | boolean | No | true | Standardizes numeric columns before clustering so no single column dominates. |
| Cluster column name | `cluster_label_column` | string | No | 'cluster' | Name of the new column added with each row's cluster assignment. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the cluster chart. |
| ID column | `id_column` | string (column name) | No | none | Optional identifier column carried through unchanged (not used as a feature). |
| Exclude columns | `exclude_columns` | array of strings (column names) | No | none | Columns to leave out of clustering entirely. |
| Features | `feature_columns` | array of strings (column names) | No | all remaining numeric columns, or inherited from Preprocess | Columns used for clustering. |
| Number of clusters | `n_clusters` | integer (2 or more) | No | used by K-Means always; by Agglomerative unless Distance threshold is set; optional for BIRCH | Fixed number of clusters to find. Not used by DBSCAN. |
| Max iterations | `max_iter` | integer | No | a library default | K-Means only — maximum refinement passes. |
| Random seed | `random_state` | integer | No | none | K-Means only — fixes randomness for reproducible results. |
| K-Means variant | `kmeans_algorithm` | string (lloyd or elkan) | No | lloyd | K-Means only — the underlying algorithm variant. |
| Neighborhood size | `eps` | number (> 0) | No | a library default | DBSCAN only — max distance between two points to be considered neighbors. |
| Min samples | `min_samples` | integer (1 or more) | No | a library default | DBSCAN only — minimum neighbors required to form a dense region. |
| Distance metric | `metric` | string (euclidean, manhattan, cosine, or minkowski) | No | euclidean | DBSCAN only — how distance between points is measured. |
| Linkage | `linkage` | string (ward, complete, average, or single) | No | ward | Agglomerative only — how distance between clusters is measured when merging. |
| Distance threshold | `distance_threshold` | number | No | none — Number of clusters is used instead | Agglomerative only — merge clusters until they are this far apart, instead of choosing a fixed cluster count. Cannot be combined with the ward linkage and a fixed cluster count together. |
| BIRCH threshold | `threshold` | number | No | a library default | BIRCH only — radius controlling how points are grouped into sub-clusters. |
| Branching factor | `branching_factor` | integer (2 or more) | No | a library default | BIRCH only — maximum children per internal node in its clustering tree. |

## How to configure

1. Clean numeric data upstream.
2. Connect Clustering, choose algorithm and features.
3. Click **Apply clustering**.

## Example workflow

```text
Read CSV → Cleaning → Clustering
```

## Tips

- Handle missing values before clustering.
- Try a few cluster counts and compare the chart.
