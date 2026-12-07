---
title: "Text Classification"
description: "Sort text into categories you define — routing, triage, tagging — with no language model involved."
section: "node-reference"
section_title: "Node Reference"
slug: "text-classification"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "text_classification"
  - "textClassification"
  - "classify_text"
url: "/documentation/node-reference/text-classification/"
last_updated: "2026-12-06"
---
# Text Classification

Sort text into categories you define — routing, triage, tagging — with no language model involved.

**Category:** Text AI

## In plain terms

Classification means sorting things into named boxes. Give this node the boxes — Payment, Account, Delivery, Refund — and it puts every row in one.

There are two ways to tell it what belongs where. **Keywords**: you list the words that signal each label, and it matches them. That is exact, explainable, and it will honestly say "unclassified" when a row matches nothing. **Examples**: you give it three or four example texts per label and it teaches itself the pattern, which catches wordings you did not think to list — but it always picks *something*, even for a row that belongs in none of your boxes, unless you set a minimum confidence.

Neither uses an AI service. Everything runs on the server, costs nothing, and gives the same answer every time.

The `label` column it writes is deliberately the shape **Train** wants as its target. So the realistic path is: classify a few hundred rows here to create labels, then use **Text Embedding → Split Data → Train** to build a proper model from them.

## When to use

You have a column of free text and you need it in buckets: support messages by department, reviews by topic, tickets by urgency. Also the fastest way to *label* a dataset so you can train a real model on it afterwards.

## Inputs

A table with a text column. Usually follows **Text Loader** or **Text Cleaner**.

## Outputs

The same rows plus a `label` column (and a `label_confidence` column unless you turn it off). For multilabel it writes a JSON array of labels plus a `label_scores` object.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Method | `method` | string | Yes | keywords | `keywords` matches the words you list, via spaCy phrase matching. `examples` fits a TF-IDF + logistic-regression classifier on your example texts at run time. |
| Labels | `labels` | array of objects | Yes |  | The categories. Each is `{ name, keywords: [...] }` for the keywords method or `{ name, examples: [...] }` for the examples method. At least two labels, exactly two for binary, and at least two examples per label for the examples method. |
| Classification type | `classification_type` | string | No | multiclass | `multiclass` picks one label from many. `binary` is the same with exactly two. `multilabel` scores each label independently and can return several, or none. |
| Column to classify | `text_column` | string | No | a column called "text", else the first text column | Which column holds the text. |
| Output column | `output_column` | string | No | label | Where the assigned label goes. This is the column to give **Train** as its `target_column`. |
| Fallback label | `fallback_label` | string | No | unclassified | Assigned when nothing matched or the best score is below `min_confidence`. Multiclass and binary only — multilabel returns an empty list instead. |
| Label threshold | `multilabel_threshold` | number | No | 0.5 | Multilabel only. A label is assigned when its score reaches this. Lower it to assign more labels per row. |
| Minimum confidence | `min_confidence` | number | No | 0 | Below this the row gets the fallback label. Most useful with the examples method, which otherwise always picks its best guess however weak. |
| Confidence column | `include_confidence` | boolean | No | true | Adds `<output_column>_confidence`, so a weak assignment is visible instead of looking as certain as a strong one. |

## How to configure

1. Connect a node with a text column into this one and make sure it has run.
2. Pick a method. **Keywords** if you can name the giveaway words; **Examples** if you would rather show than tell.
3. Add your labels. Each needs a name plus keywords (or at least two example texts).
4. Click **Classify**, then read the per-label counts and the worked example — it shows which keywords fired, so a wrong answer tells you which keyword to fix.

## Example workflow

```text
Text Loader → Text Cleaner → Text Classification → Aggregation
```

## Tips

- Multi-word keywords work and are usually better than single words: "where is my order" is a far stronger Delivery signal than "order" alone.
- A keyword score is the *share* of that label's keywords found, so a label with one precise keyword is not automatically beaten by a label with twenty vague ones.
- Watch the **unclassified** count. A high one with the keywords method means your keywords are too narrow — that is useful information, not a failure.
- The examples method never says "I do not know" on its own. If you need it to, set a minimum confidence and give it a fallback label.
- Clean before you classify. Punctuation and HTML left in the text will not stop keyword matching, but they do confuse the examples method.
- To *train* a real classifier rather than define one, use the label column from this node as the target: **Text Embedding → Split Data → Train → Evaluation → Predict**. **Predict** is the node that applies a fitted model; this one is for when you have no training data yet.
- For multilabel, start the threshold low (0.2) and raise it until the extra labels stop being useful. At the default 0.5 a keyword label needs half its keywords present.
