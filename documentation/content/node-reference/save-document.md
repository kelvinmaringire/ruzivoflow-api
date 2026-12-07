---
title: "Save Document"
description: "Turn a table of text back into a document you can open — text, PDF or Word."
section: "node-reference"
section_title: "Node Reference"
slug: "save-document"
doc_type: "node"
category: "Text AI"
category_order: 40
order: 999
aliases:
  - "save_document"
  - "saveDocument"
  - "write_document"
url: "/documentation/node-reference/save-document/"
last_updated: "2026-12-06"
---
# Save Document

Turn a table of text back into a document you can open — text, PDF or Word.

**Category:** Text AI

## In plain terms

This is the mirror of **Text Loader**. That node takes a .txt, .pdf or .docx apart into rows; this one puts rows back together into a .txt, .pdf or .docx.

Everything in between is the workflow. Load a contract, strip the boilerplate, mark up the names, and hand back something a person can open — in the format that suits what happens next. Plain text is the smallest and most portable. PDF is fixed, for sending and printing. Word keeps real heading styles, so the navigation pane works and someone can edit it.

One row becomes one block of the document, in the order the rows arrive. If a row contains blank lines, those become separate paragraphs. Rows whose text is empty are left out, and the panel tells you how many.

## When to use

The end of a Text AI pipeline: you loaded a document, cleaned or annotated or redacted it, and now want the result back as a file rather than a table.

## Inputs

A table with a text column. Works straight after **Text Loader**, **Text Cleaner**, **Entity Recognition** or any node that leaves text in a column.

## Outputs

A file in Documents, ready to download. This node ends its branch — nothing connects after it.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Format | `format` | string | Yes | txt | `txt` — plain UTF-8, with headings underlined (which is also valid Markdown). `pdf` — paginated and fixed. `docx` — real Word heading styles. |
| File name | `file_name` | string | No | the node id | Without the extension — that comes from the format. Typing one anyway is fine; it is replaced rather than appended. |
| Text column | `text_column` | string | No | a column called "text", else the first text column | Which column holds the prose. Rows are written in the order they arrive, so sort upstream if the order matters. |
| Document title | `title` | string | No | none | Written as the heading at the top, and set as the PDF's document title. |
| Heading column | `heading_column` | string | No | none | Writes a heading whenever this column's value **changes** — not on every row. Point it at **Text Loader**'s `source` column and twelve segments from two files produce two headings, not twelve. |
| Page break between sections | `page_break_between_sections` | boolean | No | false | Starts each heading on a new page. Needs a heading column, and has no meaning in plain text. |

## How to configure

1. Connect the text you want to save and make sure that node has run.
2. Pick the format, and give the file a name.
3. If the rows came from more than one document, set the heading column to whatever names them.
4. Click **Save document**, then **Download**.

## Example workflow

```text
Text Loader → Text Cleaner → Entity Recognition → Save Document
```

## Tips

- Re-running replaces the same file rather than piling up copies, so the download link stays good.
- A blank line inside a cell starts a new paragraph; a single newline stays a line break. That means text that was loaded by paragraph comes back out as paragraphs.
- The heading column is what makes multi-document pipelines readable. Without it, twelve segments from three files run together into one wall of text.
- Choose Word if anyone is going to edit the result, PDF if nobody is. The heading styles are the whole difference — a PDF converted to Word later loses them.
- Rows with no text are skipped, and the panel says how many. If that number is surprising, the text column is probably the wrong one.
- This node ends its branch. To email the document as well, put **Report** or **Send Mail** on its own path rather than trying to chain from here.
