---
title: "Tokenizer"
description: "Break text into tokens — words, sentences, subwords or characters."
section: "node-reference"
section_title: "Node Reference"
slug: "tokenizer"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "tokenizer"
  - "tokenize"
url: "/documentation/node-reference/tokenizer/"
last_updated: "2026-12-06"
---
# Tokenizer

Break text into tokens — words, sentences, subwords or characters.

**Category:** Text AI

## In plain terms

A computer does not see "I love RuzivoFlow" as three words — it sees one long string of characters. Tokenizing is the step that cuts it up, and almost everything else in text work happens on the pieces rather than the whole.

What counts as a piece is up to you. **Word** gives you `["I", "love", "RuzivoFlow"]`. **Sentence** cuts at full stops (and is careful not to be fooled by "Dr." or "3.5"). **Character** gives you single letters. **Subword** is the interesting one: it splits words into reusable fragments, so "tokenizing" becomes "tokeniz" + "##ing" — which is how modern language models read text, because it lets them handle a word they have never seen before out of pieces they have.

One honest limitation on subword mode: it learns its pieces from *your* text, not from GPT's or BERT's published vocabulary. That makes it genuinely useful for analysis and features, but the tokens will not match what a specific model produces.

## When to use

You need the units inside your text rather than the text itself: counting word frequencies, measuring vocabulary, preparing features, or splitting documents into sentences to handle one at a time.

## Inputs

A table with a text column. Usually follows **Text Loader** or **Text Cleaner**.

## Outputs

Either the same rows plus a `tokens` column (JSON, e.g. `["I","love","RuzivoFlow"]`) and a `tokens_count`, or one row per token with `token` and `token_index` — the long shape that feeds straight into **Aggregation** for word counts.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Tokenization | `mode` | string | No | word | `word`, `sentence`, `subword` or `character`. |
| Column to tokenize | `text_column` | string | No | a column called "text", else the first text column | Which column holds the text. Naming a column that does not exist is an error rather than a silent fallback. |
| Output shape | `output_mode` | string | No | column | `column` keeps one row per input row and adds the token list plus a count. `rows` returns one row per token, carrying the other columns along. |
| Token column name | `output_column` | string | No | tokens (column mode) / token (rows mode) | Renames the column the tokens land in. |
| Merges to learn | `num_merges` | integer | No | 300 | Subword mode only. How many byte-pair merges to learn from your text; clamped to 10–5000. Higher values produce longer pieces, and high enough means whole words — which defeats the point of subword splitting. |
| Keep punctuation | `include_punctuation` | boolean | No | false | Word mode only. Keeps `!`, `,` and friends as tokens of their own instead of dropping them. |
| Keep spaces | `include_whitespace` | boolean | No | false | Character mode only. Keeps spaces as tokens. |

## How to configure

1. Connect a node with a text column into this one and make sure it has run.
2. Pick a tokenization mode — the panel shows an example of each.
3. Choose the column if it did not guess right, and decide whether you want a tokens column or one row per token.
4. Click **Tokenize** and check the example: it shows one row's text and the tokens it became.

## Example workflow

```text
Text Loader → Text Cleaner → Tokenizer → Aggregation
```

## Tips

- For word frequencies, set the output to **One row per token** and follow with **Aggregation** grouped on the token column with a count — that is the whole word-count pipeline in two nodes.
- Clean before you tokenize. Punctuation and HTML left in will show up as tokens or glued to words; **Text Cleaner** is the node for that.
- The `tokens` column is JSON text, not a list, because that is how it is stored on the way to the next node. Downstream **Python Code** can `json.loads` it.
- Sentence mode knows the common abbreviations (Dr., etc., e.g.) and initials, so "J. R. Tolkien wrote it." stays one sentence, and it will not split "3.5 million".
- Subword tokens are learned per run from the column you point at, so two different datasets produce two different vocabularies. The same data always produces the same one.
- Rows that tokenize to nothing — a blank cell — drop out of the one-row-per-token output. They would only become null tokens and corrupt any count.
