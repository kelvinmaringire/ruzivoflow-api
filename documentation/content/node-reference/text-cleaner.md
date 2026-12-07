---
title: "Text Cleaner"
description: "Strip the noise out of text — HTML, links, emojis, punctuation, stopwords — before anything else reads it."
section: "node-reference"
section_title: "Node Reference"
slug: "text-cleaner"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "text_cleaner"
  - "textCleaner"
  - "clean_text"
url: "/documentation/node-reference/text-cleaner/"
last_updated: "2026-12-06"
---
# Text Cleaner

Strip the noise out of text — HTML, links, emojis, punctuation, stopwords — before anything else reads it.

**Category:** Text AI

## In plain terms

Real text is full of things that are not words: HTML tags from a web page, links, email addresses, emojis, stray punctuation. If you feed that straight into a search, a word count or a language model, all of it gets treated as content.

This node takes it out. Each cleaning job is a checkbox, so you pick only the ones you want, and you can see the effect immediately in the before/after panel.

The one thing you cannot change is the *order* they run in, and that is deliberate. Order matters more than it looks: strip the punctuation before the HTML and every `<p>` tag collapses into a stray letter "p" sitting in the middle of your sentence. The node always runs them in an order that avoids those traps, and lists them on screen in that same order, numbered.

## When to use

You have text that came from the real world (a web page, a review, an email, a PDF) and you want the words without the mess. Almost always the step straight after **Text Loader**.

## Inputs

A table with at least one text column.

## Outputs

The same table with the chosen columns cleaned — either overwritten in place or written alongside the originals as `<column>_clean`. The panel also shows a before/after example and how many characters were removed.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Operations | `operations` | object of booleans | Yes |  | Which cleaning jobs to run: `remove_html`, `normalize_unicode`, `remove_urls`, `remove_emails`, `remove_emojis`, `strip_accents`, `lowercase`, `remove_punctuation`, `remove_special_characters`, `remove_stopwords`, `collapse_spaces`, `normalize_whitespace`. All default to off. They are applied in that fixed order no matter what order you list them in. |
| Columns to clean | `text_columns` | array of strings | No | every text column | Leave empty to clean every text column in the input. A column named here that does not exist is an error rather than a silent skip — it usually means something upstream renamed it. |
| Extra stopwords | `extra_stopwords` | array of strings | No | [] | Words to drop in addition to the built-in English list. Only used when `remove_stopwords` is on. Non-English stopwords go here. |
| Write results to | `output_mode` | string | No | replace | `replace` overwrites each cleaned column. `new_column` keeps the original and writes the cleaned text beside it, which is what you want when the raw text still has to be readable downstream. |
| New column suffix | `output_suffix` | string | No | _clean | Appended to the column name when `output_mode` is `new_column`. |

## How to configure

1. Connect a node with text columns into this one and make sure it has run.
2. Double-click to open the panel. Pick a preset (**Basic tidy**, **NLP ready**, **Letters only**) or tick operations one at a time.
3. Optionally narrow it to specific columns, and choose whether to overwrite or add a new column.
4. Click **Apply cleaning** and read the before/after example to check it did what you expected.

## Example workflow

```text
Text Loader → Text Cleaner → Aggregation
```

## Tips

- The numbers beside each operation are the order they run in, not a priority — you cannot reorder them, and that is what stops the common mistakes.
- Use **Add a new column** while you are still experimenting. It keeps the original text so you can compare, and you can switch to replacing later.
- **Remove duplicate spaces** keeps your line breaks; **Normalize whitespace** flattens everything to one line. If you want to keep paragraphs, use the first.
- Stopword matching ignores case, so **Remove stopwords** works whether or not **Lowercase** is also ticked.
- Contractions survive sensibly: "don't" becomes "dont", not "don t", so you do not end up with a meaningless one-letter token.
- Cleaning is destructive and there is no undo on the data itself — but the node never touches its input, so you can always re-run the upstream node.
- With no columns chosen it cleans *every* text column, which after a **Text Loader** includes the `source` column holding the file name. Harmless, but if you want the metadata left alone, pick `text` explicitly.
