---
title: "Entity Recognition"
description: "Pull the names out of the text — people, organisations, places, dates, money."
section: "node-reference"
section_title: "Node Reference"
slug: "entity-recognition"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "ner"
  - "NER"
  - "named_entity_recognition"
  - "Named Entity Recognition"
  - "extract_entities"
url: "/documentation/node-reference/entity-recognition/"
last_updated: "2026-12-06"
---
# Entity Recognition

Pull the names out of the text — people, organisations, places, dates, money.

**Category:** Text AI

## In plain terms

A sentence like "President Emmerson Mnangagwa visited Harare on Monday" contains three facts, but as a block of text you cannot count them. This node finds them and says what they are:

- Emmerson Mnangagwa → PERSON
- Harare → LOCATION
- Monday → DATE

Once they are in columns you can group them, chart them, or join them to something else — "which organisations came up most this quarter" is a two-node workflow instead of a reading exercise.

It runs a spaCy model on this server, so there is no API key and no per-row cost. That model learned from English news text, so it is strong on names that look like news and weak on ones that do not. When it gets a name wrong, add that name yourself — your phrases beat the model.

## When to use

Turning prose into facts you can count: who is mentioned in these articles, which companies appear in these contracts, what dates and amounts are in these emails.

## Inputs

A table with a text column. Works straight after **Text Loader**, **Text Cleaner**, or any reader node.

## Outputs

Depends on the output shape. `entities` gives one row per entity with `entity`, `entity_type` and the character offsets. `columns` keeps your rows and adds `entity_person`, `entity_location` and so on. `annotated` adds the text with the entities marked in place.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Output shape | `output_mode` | string | No | entities | `entities` — one row per entity, the structured table, and the one to feed **Aggregation**. `columns` — keeps the row count and adds a column per type, so the result can still be filtered or charted against the rest of the row. `annotated` — the text with entities marked in place, for reading. |
| Text column | `text_column` | string | No | a column called "text", else the first text column | Which column holds the prose. |
| Entity types | `entity_types` | array of strings | No | PERSON, ORGANIZATION, LOCATION, DATE, TIME, MONEY, PERCENT, PRODUCT, EVENT | Also available: GROUP, WORK_OF_ART, LAW, LANGUAGE, QUANTITY, ORDINAL, NUMBER. The last two are off by default because they fire on every figure in the corpus and bury the names. |
| Your own entities | `extra_entities` | array of {text, type} | No | none | Phrases the model does not know, and what they are. These win over anything the model found in the same words, so they are a correction as well as an addition. Any type name works, including one of your own. |
| spaCy pipeline | `spacy_model` | string | No | en_core_web_md | Must include an entity recogniser. `sm` is faster and less accurate, `lg` is slower and better. |
| spaCy labels | `use_spacy_labels` | boolean | No | false | Report `GPE`, `LOC`, `FAC` and `ORG` instead of `LOCATION` and `ORGANIZATION`. The type filter still uses this node's names either way. |
| Exact case | `case_sensitive` | boolean | No | false | Match your own phrases exactly as typed. Off by default, so one pattern covers "Econet Wireless" and "ECONET WIRELESS". |
| Keep empty rows | `keep_rows_without_entities` | boolean | No | false | `entities` mode only. Keeps rows where nothing was found, with the entity columns blank, instead of dropping them. |
| Column prefix | `column_prefix` | string | No | entity_ | `columns` mode only. |
| Annotated column | `output_column` | string | No | annotated_text | `annotated` mode only. |

## How to configure

1. Connect a table with a text column and make sure that node has run.
2. Pick the output shape. If you are not sure, leave it on one row per entity and look at what comes back.
3. Click **Find entities**. Read the marked-up samples first — they show you what the model saw far faster than the type tally does.
4. Anything it got wrong, add under **Your own entities** and run it again.

## Example workflow

```text
Text Loader → Text Cleaner → Entity Recognition → Aggregation
```

## Tips

- The model reads English news-style prose. Capitals and punctuation are signal to it — do not lowercase or strip punctuation in **Text Cleaner** before this node, or you will take away most of what it uses.
- It is unreliable on names it was not trained on. Zimbabwean surnames, local companies and local currency amounts are the common misses, and the fix is to add them as your own entities rather than to change any setting.
- GPE, LOC and FAC are all reported as LOCATION, because they are all what a person means by "where". Turn on spaCy labels if you need the distinction back.
- Use one row per entity, then **Aggregation** grouped by `entity`, to count mentions. That two-node pair is what this node is usually for.
- Use a column per type when you want to keep the original row — filtering "articles that mention a person and a date" needs the row intact.
- Long documents give the model more context and give you fewer, longer rows. **Text Loader**'s paragraph and chunk modes are a good input either way.
- Entities are found per row, so the same name in two rows is two entities. Count unique names with **Aggregation** rather than reading the entity total.
