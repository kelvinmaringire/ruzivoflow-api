---
title: "Text Embedding"
description: "Turn text into vectors so rows can be compared by meaning rather than by wording."
section: "node-reference"
section_title: "Node Reference"
slug: "text-embedding"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "text_embedding"
  - "textEmbedding"
  - "embed_text"
url: "/documentation/node-reference/text-embedding/"
last_updated: "2026-12-06"
---
# Text Embedding

Turn text into vectors so rows can be compared by meaning rather than by wording.

**Category:** Text AI

## In plain terms

A computer cannot compare two sentences directly. An embedding turns each one into a long list of numbers — a vector — positioned so that texts *about the same thing* end up near each other. "I like this phone" and "This smartphone is great" share no words at all, but a good embedding puts them close together, because they mean nearly the same thing.

Once your text is vectors, a lot becomes possible: find the most similar rows, group rows by topic, spot near-duplicates, or retrieve the passages that answer a question.

There are two providers and the difference genuinely matters. **spaCy word vectors** work on meaning: every word carries a vector learned from the company it keeps, and a row is the average of its words. **Local TF-IDF** only measures which *words* a row contains, so it will score those two phone sentences as nearly unrelated. Both run entirely on your own server: no API key, no bill, no network, and the same input always gives the same answer.

Be realistic about what averaging word vectors buys you, because it is not magic. On sentences and paragraphs spaCy is clearly the better of the two — measured on twenty-word paraphrases it pairs up 8 rows out of 16 against TF-IDF's 6. On very short rows it is *worse*: on this project's own eight four-word test pairs it finds 1 twin where TF-IDF finds 2, because averaging four vectors throws away word order and composition and leaves too little signal. The rule of thumb: a sentence or more, use spaCy; a few words, try both and read the most-similar-rows panel.

The one thing spaCy needs is its language model installed on the server — the standard `en_core_web_md` package. If it is missing the node stops and tells you the exact command to install it, rather than quietly handing back lexical vectors you would mistake for semantic ones.

## When to use

Semantic search, document search, recommendations, duplicate detection, clustering by topic, RAG, matching questions to documents — anything where "these two say the same thing" matters more than "these two share words".

## Inputs

A table with a text column. Usually follows **Text Loader** or **Text Cleaner**.

## Outputs

The same rows plus the vector — either one JSON `embedding` column, or one numeric column per dimension (`embedding_0`, `embedding_1`, …), which is the shape **Clustering** and **Train** need. The panel also lists the most similar row pairs it found.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Provider | `provider` | string | Yes | spacy | `spacy` for semantic vectors from a local pipeline (free, offline, no key — needs the model installed). `tfidf` for local lexical vectors (free, offline, no model, compares wording not meaning). spaCy is the better choice on sentences and paragraphs; on rows of only a few words it has too little to average and TF-IDF often beats it. |
| — | `execute_embedding` | boolean | Yes | false | Must be true for the node to generate anything. Pressing **Embed** sets it; **Save settings only** does not, and a workflow run sets it automatically. It exists so a large table is not re-embedded on every panel save. |
| Column to embed | `text_column` | string | No | a column called "text", else the first text column | Which column holds the text. |
| Dimensions | `dimensions` | integer | No | 300 | How wide the vector is, clamped to 8–3072. For spaCy the model's own width is the ceiling — 300 for `en_core_web_md`, 96 for `en_core_web_sm` — so asking for more gives you the model's width, and asking for less reduces it with SVD. Smaller is cheaper to store and faster to compare; larger keeps more nuance. |
| spaCy pipeline | `spacy_model` | string | No | en_core_web_md | spaCy only. `en_core_web_md` is what the server ships with: 300-dimension word vectors, about 40MB. `en_core_web_lg` is the same width over a much larger vocabulary (~500MB) and is better on rare or specialist words, if an administrator installed it. `en_core_web_sm` has *no* word vectors and falls back to 96-dimension contextual tensors — usable, but the weakest of the three. Any other installed model name works too, which is how you embed a language other than English. |
| How the words are combined | `pooling` | string | No | content | spaCy only. A row vector is the average of its word vectors; this decides which words are averaged. `content` skips stopwords and punctuation, which matters more than it sounds — "The battery dies within hours" is half function words, and averaging those in drags every row toward the same bland centre. `mean` is spaCy's own `Doc.vector`, a plain average over every token. |
| Store the vector as | `output_mode` | string | No | vector | `vector` adds one JSON column. `columns` spreads it across numeric columns, capped at 512. |
| Column name | `output_column` | string | No | embedding | Name of the vector column, or the prefix for the numeric columns. |
| Normalize | `normalize` | boolean | No | true | Scales every vector to unit length so cosine similarity is a plain dot product. Leave it on: an averaged word vector is not unit length to begin with, and neither is an SVD-reduced one, so un-normalized similarities come out quietly mis-scaled. |

## How to configure

1. Connect a node with a text column into this one and make sure it has run.
2. Choose a provider. Read the badge — **semantic** or **lexical** — before you pick.
3. Pick the column and the width. For spaCy, leave the pipeline on `en_core_web_md` unless an administrator told you otherwise.
4. Choose **One JSON column** to keep things tidy, or **One column per dimension** if a Clustering or Train node comes next.
5. Click **Embed**. Then read the most-similar-rows list: that is the check on whether the vectors actually capture what you meant.

## Example workflow

```text
Text Loader → Text Cleaner → Text Embedding → Clustering
```

## Tips

- Nothing is embedded until you press **Embed**. Editing settings saves configuration only — otherwise every keystroke would re-embed the whole table.
- The most-similar-rows panel is the fastest sanity check there is. If two rows you know mean the same thing are not near each other, the provider or the column is wrong — and on short text that is worth checking against **both** providers before you build on the result.
- For clustering or training, set the output to **One column per dimension** — those nodes need numbers, not a JSON blob. Keep the dimensions modest so you do not end up with hundreds of columns.
- Run **Text Cleaner** first if your text has HTML, URLs or boilerplate in it. Do *not* have it strip stopwords for this node — spaCy's `content` pooling already drops them, and removing them earlier only makes the text harder for the tokenizer to read.
- Vectors from different providers, models, pooling settings or widths are not comparable with each other. Re-embed everything with the same settings if you change any of them.
- Rows with no text become zero vectors rather than errors, and the panel tells you how many there were.
- If the run stops saying the model is not installed, that is a server-side fix — `python -m spacy download en_core_web_md` — not something to work around by switching to TF-IDF, unless wording really is what you are comparing.
- Nothing here calls an external service, so there is no per-run cost and no usage recorded against your account. Embedding a large table does take real server time, which is what the **Embed** button is guarding.
