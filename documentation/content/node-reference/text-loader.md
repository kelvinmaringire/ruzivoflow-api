---
title: "Text Loader"
description: "Turn a text, PDF or Word document into a table of text you can work with."
section: "node-reference"
section_title: "Node Reference"
slug: "text-loader"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "text_loader"
  - "textLoader"
  - "load_text"
url: "/documentation/node-reference/text-loader/"
last_updated: "2026-12-06"
---
# Text Loader

Turn a text, PDF or Word document into a table of text you can work with.

**Category:** Text AI

## In plain terms

Every other starting node in Ruzivoflow expects data that is already in rows and columns. A PDF contract or a Word report is not — it is just writing. This node bridges the two: it opens the document, pulls the words out, and hands you a normal table where each row is a piece of that text.

How big each piece is is up to you. Leave it on **Whole document** and you get one row containing everything, which is what a summariser downstream wants. Switch to **Page** and each PDF page becomes its own row, so you can filter down to just the pages that mention a term. **Paragraph** and **Fixed-size chunk** cut it finer still.

One thing worth knowing about PDFs: if yours was made by scanning paper, the pages are photographs, not text, and there is nothing in them to extract. The node tells you so rather than handing back an empty table.

## When to use

Your source is prose rather than a spreadsheet — a contract, a policy, a stack of meeting notes, a report someone emailed you as a PDF. This is the starting node for anything in the Text AI category.

## Inputs

None — this is a starting node. Its input is a `.txt`, `.md`, `.pdf` or `.docx` file from Documents.

## Outputs

A table with one row per text segment, and the columns `segment_index`, `source`, `page`, `text`, `characters` and `words`. Because it is an ordinary table, everything downstream works on it: **Filter** to keep only the pages that mention a term, **Save File** to export, **Aggregation** to count words per page.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| File | `file_id` | integer (document ID) | Yes |  | The `.txt`, `.md`, `.pdf` or `.docx` document selected from Documents. The older `.doc` format is not supported — re-save it as `.docx` first. |
| Split into | `split_mode` | string | No | document | What one row holds. `document` = all the text in a single row. `page` = one row per PDF page (`.txt` and `.docx` have no pages, so this behaves like `document` for them). `paragraph` = one row per blank-line-separated block. `chunk` = equal-length character windows. |
| Chunk size | `chunk_size` | integer | No | 1000 | Characters per chunk. Only used when `split_mode` is `chunk`; values outside 50–20000 are clamped into that range. |
| Overlap | `chunk_overlap` | integer | No | 100 | How many characters each chunk repeats from the end of the one before it, so a sentence cut across a boundary still appears whole somewhere. Must be smaller than the chunk size. |
| Trim whitespace | `strip_whitespace` | boolean | No | true | Trims leading and trailing whitespace from each segment. |
| Drop blank segments | `drop_empty_segments` | boolean | No | true | Removes segments that are blank once trimmed — the gaps between paragraphs, and the empty text layer of a page that is all images. |

## How to configure

1. Double-click the node to open its panel.
2. Choose a document from Documents (or upload one).
3. Pick how to split it — leave it on **Whole document** if you are not sure.
4. Click **Load Text** and check the preview.

## Example workflow

```text
Text Loader → Filter → Save File
```

## Tips

- The preview shortens each segment so the table stays readable. The full text is what downstream nodes receive.
- A scanned PDF has no text layer to read. Run it through OCR first, then upload the searchable version.
- Word tables are read in place, between the paragraphs around them, with cells tab-separated.
- Use `page` mode plus a **Filter** on the `text` column to find which pages of a long PDF mention something.
- A PDF has no blank lines of its own — its paragraph breaks are gaps on the page. Pages are read with layout preserved so `paragraph` mode can find them, and the spacing that positions each line is stripped back off afterwards. The same document as a PDF and as a `.txt` should give you the same segments.
- A page with only a picture on it extracts to nothing and is dropped, so page numbers in the output can have gaps. Turn off **Drop blank segments** to see every page.
