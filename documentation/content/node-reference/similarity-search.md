---
title: "Similarity Search"
description: "Find the rows that mean the same thing as your query, however differently they are worded."
section: "node-reference"
section_title: "Node Reference"
slug: "similarity-search"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "similarity_search"
  - "similaritySearch"
  - "search_similar"
url: "/documentation/node-reference/similarity-search/"
last_updated: "2026-12-06"
---
# Similarity Search

Find the rows that mean the same thing as your query, however differently they are worded.

**Category:** Text AI

## In plain terms

Ordinary search looks for the words you typed. This looks for the *meaning*. Search a support inbox for "How can I reset my password?" and it finds "I forgot my login password" and "Where do I change my password?" — even though the second shares almost no words with what you asked.

It works by turning every document, and your query, into a list of numbers positioned so that things about the same topic end up near each other. Then it measures which documents sit closest.

By default it does that embedding itself, so you can point it at a table and search immediately. If you already have a **Text Embedding** node in the pipeline, tell this node which column holds the vectors and it will reuse them instead — which matters once your corpus is large enough that re-embedding it on every search is wasteful.

This is the retrieval step that RAG is built on: find the handful of relevant documents first, then do something with just those.

## When to use

Document search, finding duplicate or near-duplicate tickets, matching a question to the passages that answer it, or pulling the relevant context for a RAG pipeline.

## Inputs

A table of documents. Works straight after **Text Loader** or **Text Cleaner**, or after **Text Embedding** to reuse vectors it already computed.

## Outputs

The matching rows, ranked, with a `similarity` score and a `rank` column. Everything else from the input table comes along, so you keep the ids and metadata you need.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Query | `query` | string | Yes |  | The text to find similar rows for. This is the search box. |
| Similarity metric | `metric` | string | No | cosine | `cosine` compares direction and ignores length — the usual choice for text. `euclidean` is straight-line distance, reported as 1/(1+d) so higher still means closer. `dot` rewards long vectors as well as close ones, so it tends to favour wordier rows. |
| Documents column | `text_column` | string | No | a column called "text", else the first text column | Which column holds the documents being searched. |
| Reuse vectors from | `vector_column` | string | No | none — the node embeds the text itself | Reuse an upstream **Text Embedding** node's vectors. They must come from its spaCy provider; TF-IDF vectors are refused, because that space is fitted on its own corpus and a new query cannot be placed in it. |
| Results | `top_k` | integer | No | 10 | How many matches to return. `0` returns every row, still ranked. |
| Minimum score | `min_similarity` | number | No | none | Drop matches below this. Left unset nothing is dropped — what counts as "relevant" depends on the metric and the corpus, so there is no safe default. |
| Score column | `output_column` | string | No | similarity | Name of the score column. |
| Rank column | `include_rank` | boolean | No | true | Adds a `rank` column, 1 for the closest match. |
| spaCy pipeline | `spacy_model` | string | No | en_core_web_md | Used to embed the query. Must match whatever produced the corpus vectors, or the two are not comparable. |
| Pooling | `pooling` | string | No | content | How a row of words becomes one vector. Must match the upstream **Text Embedding** node when reusing its vectors. |

## How to configure

1. Connect the documents you want to search into this node and make sure that node has run.
2. Type a query. Press Enter or click **Search**.
3. Read the ranked matches. If the right document is not near the top, the documents column is probably wrong, or the corpus needs cleaning.
4. Optionally set a minimum score once you can see what a good match scores on your own data.

## Example workflow

```text
Text Loader → Text Cleaner → Text Embedding → Similarity Search
```

## Tips

- Set the results count to 0 and add a minimum score instead when you want "everything relevant" rather than "the best few".
- Cosine is almost always the right metric for text. Dot product favours longer documents, which is occasionally what you want and usually not.
- There is no universal cut-off for "relevant". Run one search, look at where the scores fall off, and set the minimum from that.
- Reusing an upstream **Text Embedding** node's vectors saves re-embedding the corpus on every search. Keep the spaCy pipeline and pooling identical in both nodes or the query lands in a different space.
- A query and a corpus embedded by different means cannot be compared, and this node refuses rather than returning plausible nonsense. That refusal is doing you a favour.
- Short documents are what averaged word vectors handle best. Very long ones average out into something bland — split them with **Text Loader**'s chunk mode first.
- The whole input row travels with each match, so ids, dates and metadata are still there for the node that comes next.
