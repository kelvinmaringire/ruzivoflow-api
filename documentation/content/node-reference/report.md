---
title: "Report"
description: "Turn the whole workflow into a finished PDF or Word report — charts, tables, findings and all."
section: "node-reference"
section_title: "Node Reference"
slug: "report"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 999
aliases:
  - "report"
url: "/documentation/node-reference/report/"
last_updated: "2026-12-06"
---
# Report

Turn the whole workflow into a finished PDF or Word report — charts, tables, findings and all.

**Category:** Miscellaneous

## In plain terms

Every other node produces data. This one produces a **document**.

Point it at your pipeline, press **Generate report**, and it writes a real report: a cover page, an executive summary, an introduction explaining where the data came from, a methodology table listing what each step did, every chart on the canvas, your result tables, any model metrics, key findings, and a conclusion.

It reads what the other nodes have already produced, so run them first — the report is a snapshot of the workflow as it currently stands.

The charts in the document are your actual charts: each one is rendered by **Plotly**, from the figure that chart node saved, so what lands on the page is what you built on the canvas.

Two things people ask about. First, you only connect it to **one** table, but it still includes all your charts: chart nodes have no output port, so they can never be wired onward, and the report finds them on the canvas instead. Second, nothing is generated until you press the button — editing the title or flipping a section off never re-renders the document.

## When to use

Someone needs the analysis as a document rather than a canvas: a client deliverable, a monthly pack, a board summary, or a record of what the pipeline found on a given day.

## Inputs

One upstream table — the report’s primary dataset. The report itself covers every node on the canvas, not just that branch.

## Outputs

A downloadable PDF or .docx — emitted on the node’s **document** port so a delivery node such as Send Mail can attach and send it. The executive summary, findings and conclusion also appear in the panel.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Format | `format` | string (pdf \| docx) | Yes | pdf | PDF for a finished, fixed-layout document. Word (.docx) when the reader needs to edit it — you get real Word headings (so the navigation pane works), styled tables and reflowing text, not a converted PDF. |
| Title | `title` | string | No | "<workflow name> Report" | The cover title, also written into the document properties. |
| Subtitle | `subtitle` | string | No | (none) | An optional line under the title — typically the reporting period or the audience. |
| Prepared by | `author` | string | No | (none) | Shown on the cover and stored as the document author. |
| File name | `file_name` | string | No | the title, then the node id | Filename stem, without the extension. Regenerating replaces this node’s previous file rather than piling up copies. |
| What to cover | `scope` | string (workflow \| upstream) | No | workflow | **workflow** covers every node on the canvas. **upstream** narrows to this node’s ancestry plus the charts branching off it — use it when one canvas holds two independent pipelines with a Report each. |
| Sections | `sections` | object of booleans | No | all on | Toggles for cover, executive summary, introduction, data sources, methodology, charts, result tables, model metrics, key findings, conclusion and appendix. A section with nothing to show is skipped automatically. |
| Chart styling | `chart_theme` | string (print \| canvas) | No | print | Either way the chart is rendered by Plotly from the chart node’s own saved figure and keeps its own series colours. **print** re-themes the surrounding chrome — white background, dark text and axes — so it reads on paper. **canvas** keeps the editor’s dark styling exactly as you see it on screen. |
| Rows per table | `table_max_rows` | integer (1–100) | No | 15 | How many rows each result table shows. Tables in the document are previews — the full data stays in the pipeline. |
| Include intermediate tables | `include_all_tables` | boolean | No | false | Off, the report prints only result tables — the ones no other data node consumes — so the answer isn’t buried under its own working. On, every step’s table is printed too. |
| Gemini narrative | `use_ai` | boolean | No | true | Have Gemini write the executive summary, key findings and conclusion by interpreting the report’s own numbers. It is only ever given figures that also appear in the tables and charts, so every claim can be checked against the page it sits next to. |
| Focus | `ai_instructions` | string | No | (none) | Optional steer for the narrative, e.g. "focus on regional performance and call out anything that dropped quarter on quarter". |
| Generate | `execute_report` | boolean | No | false | Set by the **Generate report** button and by a workflow run. It exists so that ordinary panel saves — which also run the node — never silently re-render the document or re-bill its Gemini call. A node created any other way (e.g. by the AI assistant) must set it to true or no file is produced. |

## How to configure

1. Build and run your pipeline first — the report is a snapshot of what the nodes have already produced.
2. Add a **Report** node and connect the table the report is mainly about into its left port.
3. Choose PDF or Word, and set a title (and author, if this is going to someone).
4. Turn off any sections you don’t want, and pick whether Gemini writes the narrative.
5. Press **Generate report**, then **Download report**.

## Example workflow

```text
Read CSV → Cleaning → Aggregation → Bar Chart, with Aggregation → Report
```

## Tips

- Run your charts before generating. The report embeds each chart node’s saved figure, so a chart you never generated won’t appear.
- The Report node’s output port carries the finished **document**, not a table — connect it to a delivery node (Send Mail) to have the report sent. It won’t connect to a chart or transform, which is deliberate: a report is not a dataset.
- In a full workflow run the Report node is deliberately executed **last** — and anything it feeds runs after it — so it always sees every other node’s finished output and its document exists before anything tries to send it.
- Charts are rendered by Plotly from each chart node’s own figure, so the document shows the chart you built. By default only the chrome is re-themed for paper (white background, dark axes); set Chart styling to **canvas** to keep the editor’s dark look.
- If Gemini is unavailable, the summary, findings and conclusion are still written from the same numbers. The report never fails just because the model is down; the panel tells you when it fell back.
- A pie or treemap in the report is followed by the values behind it, because reading exact numbers off those shapes is guesswork.
- Word output is a real .docx with proper heading styles — open it in Word and Insert → Table of Contents just works.
- Generating replaces this node’s previous document, so re-running a monthly report doesn’t leave a trail of duplicates in Documents.
