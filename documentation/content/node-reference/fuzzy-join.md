---
title: "Fuzzy Join"
description: "Link rows across two tables when text keys are similar but not identical."
section: "node-reference"
section_title: "Node Reference"
slug: "fuzzy-join"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 108
node_type: "sourceTargetAnchor"
aliases:
  - "fuzzy_join"
  - "FuzzyJoin"
url: "/documentation/node-reference/fuzzy-join/"
images:
  - "/static/assets/documentation/miscellaneous/fuzzy_join.webp"
last_updated: "2026-12-06"
---
# Fuzzy Join

Link rows across two tables when text keys are similar but not identical.

**Category:** Miscellaneous · **Ports:** Input and output (left + right ports)

![Screenshot of the Fuzzy Join node](/static/assets/documentation/miscellaneous/fuzzy_join.webp)

## In plain terms

This works like **Merge**, but for situations where the matching text isn't exactly identical — think "Jon Smith" vs. "John Smith", or "Acme Corp." vs. "ACME Corporation". Instead of requiring an exact match, **Fuzzy Join** scores how similar two pieces of text are and links rows whose similarity score is high enough.

The **Matching threshold** controls how strict this is — a higher threshold (closer to 100) only accepts near-perfect matches, while a lower threshold accepts looser, more approximate matches (which also raises the risk of linking rows that shouldn't actually be linked).

## When to use

Names almost match—typos, abbreviations, or extra words—so exact Merge keys fail.

## Inputs

**Two** upstream tables.

## Outputs

A joined table with match scores for the linked rows.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Match columns | `match_keys` | {left: array of strings, right: array of strings} | Yes |  | Text columns compared for a fuzzy match between the two tables. |
| Dataset weighting | `datasets` | object ({primary: {name, pre_cleaned}, lookup: {name, weight, pre_cleaned}}) | No | equal weighting, not pre-cleaned | Optional labels and a lookup-side weight (0–2) used to break ties between equally good matches. |
| Matching method | `scorer` | {method: string} | No | token_set_ratio | The text-similarity algorithm: token_set_ratio, WRatio, token_sort_ratio, partial_ratio, or ratio. |
| Matching threshold | `matching_threshold` | number (0–100) | No | 80 | Minimum similarity score for two values to count as a match. |
| Max matches per row | `max_matches_per_row` | integer (1, 3, 5, or 10) | No | 1 | How many candidate matches to keep for each row. |
| Normalize before comparing | `use_rapidfuzz_processor` | boolean | No | true | Applies light text cleanup (case, punctuation) before comparing values. |
| Cleanup profile | `preprocessing_profile` | string (strict, default, aggressive, or custom) | No | default | How aggressively text is cleaned before matching. |
| Stopwords | `stopwords` | array of strings | No | none | Words ignored when matching. Only used with the aggressive profile. |
| Custom cleanup rules | `custom` | object (lowercase, trim, remove_punctuation, remove_stopwords, unicode_normalize, transliterate — all booleans — plus stopwords) | No | not used | Fine-grained cleanup toggles. Only used when Cleanup profile is set to custom. |
| Tie-breaking | `conflict_resolution` | {strategy, min_score_gap, score_gap_type, use_dataset_weight_tiebreak} | No | highest score wins | How ties between equally good matches are resolved. |
| Output shape | `output` | {mode, unmatched_handling, columns} | No | enriched table, unmatched rows kept | Whether to return the original table enriched with match info, or a dedicated match table, and how the added columns are labeled. |
| Blocking | `blocking` | {enabled, strategy, length_bucket_size, key_normalization} | No | off | An optional speed-up that only compares rows in the same rough bucket first. |
| Max candidate pairs | `max_candidate_pairs` | integer | No | a safe internal cap | Upper limit on how many row-pairs are compared, to keep large joins fast. |
| Cache normalized text | `cache_normalized_strings` | boolean | No | true | Performance option — reuses cleaned text across comparisons. |

## How to configure

1. Connect two upstream tables.
2. Choose the fuzzy key columns and set the matching threshold.
3. Dry-run if available, then **Apply fuzzy join**.

## Example workflow

```text
Read CSV + Read CSV → Fuzzy Join → Cleaning
```

## Tips

- Start with a higher threshold and loosen it if too few rows match.
