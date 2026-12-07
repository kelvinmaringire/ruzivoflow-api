---
title: "Sentiment Analysis"
description: "Score how positive or negative each row reads — reviews, tickets, survey answers, social posts."
section: "node-reference"
section_title: "Node Reference"
slug: "sentiment-analysis"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "sentiment_analysis"
  - "sentimentAnalysis"
  - "sentiment"
url: "/documentation/node-reference/sentiment-analysis/"
last_updated: "2026-12-06"
---
# Sentiment Analysis

Score how positive or negative each row reads — reviews, tickets, survey answers, social posts.

**Category:** Text AI

## In plain terms

This reads each row and decides whether it sounds positive, negative or neither. "I absolutely love this product" comes back Positive; "the service was terrible" comes back Negative.

It works from a built-in list of sentiment-carrying words plus the grammar around them, which is the part that matters. "Not great" is not the same as "great", and "absolutely terrible" is worse than "terrible" — so the node uses spaCy's grammatical analysis to attach each *not* and each *absolutely* to the exact word it modifies, rather than guessing from what happens to sit nearby. A contrastive "but" flips the emphasis too: "the food was great but the service was appalling" is a complaint, and it is scored as one.

No AI service is involved. It runs on the server, costs nothing, and gives exactly the same answer every time — which matters if you are tracking sentiment over months.

The honest limits: it cannot detect sarcasm, and it does not know your industry's vocabulary. Both are visible rather than hidden — the panel shows which words drove each score, and tells you how many rows contained no sentiment word at all.

## When to use

You want the mood of a column of free text: which reviews are complaints, whether feedback improved after a release, which support tickets are angry.

## Inputs

A table with a text column. Usually follows **Text Loader** or **Text Cleaner**.

## Outputs

The same rows plus `sentiment` (the label), `sentiment_score` (confidence in that label, 0.5–1) and `sentiment_polarity` (signed, −1 to 1). Polarity is the one to average or chart; a label cannot be averaged.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Scale | `scale` | string | No | three | `three` gives Negative / Neutral / Positive. `five` adds Very Negative and Very Positive for emphatic text. |
| Column to score | `text_column` | string | No | a column called "text", else the first text column | Which column holds the text. |
| Output column | `output_column` | string | No | sentiment | Where the label goes. The score and polarity columns take their names from it. |
| Neutral band | `neutral_band` | number | No | 0.25 | Absolute polarity below which a row reads as Neutral. Raise it to put more rows on the fence, lower it to force more off. |
| Strong band | `strong_band` | number | No | 0.72 | Five-point scale only. One strong word on its own lands around 0.65; it takes an intensifier, shouting or several words together to clear 0.72. Set it lower and every ordinary complaint files as Very Negative, which makes the five-point scale no more useful than the three-point one. |
| spaCy pipeline | `spacy_model` | string | No | en_core_web_md | Must include a parser. A tokenizer-only pipeline is refused rather than silently scoring worse, because negation and intensifiers are attached through the dependency tree. |
| Domain words | `extra_lexicon` | object | No | none | Your own words and scores, from −1 to 1, layered over the built-in list. This is how "sick" becomes praise, or a product name stops reading as a complaint. |
| Confidence column | `include_score` | boolean | No | true | Adds `<output_column>_score`. |
| Polarity column | `include_polarity` | boolean | No | true | Adds `<output_column>_polarity`, the signed number to average or chart. |

## How to configure

1. Connect a node with a text column into this one and make sure it has run.
2. Choose three-point or five-point, and the column to score.
3. Click **Analyse**, then read the worked example — it shows which words drove the score and which were negated.
4. Check the "rows with no sentiment words" figure. If it is high, the lexicon does not cover your vocabulary — add the missing terms under **Domain words**.

## Example workflow

```text
Text Loader → Text Cleaner → Sentiment Analysis → Aggregation
```

## Tips

- Average the `sentiment_polarity` column, never the label. Follow with **Aggregation** grouped by month for a sentiment-over-time chart.
- The example panel is the fastest way to debug a wrong answer: it names the words that produced it, so you know which lexicon entry to override.
- A high "rows with no sentiment words" count is information, not a failure — those rows are Neutral by default rather than by measurement.
- Sarcasm is beyond any lexicon. If your text is heavily ironic, label a sample by hand and use **Text Classification**'s examples method instead.
- Do not strip punctuation before this node if you can help it — exclamation marks are signal here, and so is SHOUTING. Cleaning is still worth it for HTML and URLs.
- Negation is attached grammatically, so "I do not think this is good" is handled correctly, which a keyword-window approach gets wrong.
- A contrastive "but" makes the second clause carry the sentence, which is almost always what the writer meant.
