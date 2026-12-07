---
title: "Build with AI"
description: "Describe a workflow in everyday language and let Ruzivoflow place nodes for you."
section: "ai-assistant"
section_title: "AI Assistant"
slug: "build-with-ai"
order: 1
doc_type: "guide"
url: "/documentation/ai-assistant/build-with-ai/"
images:
  - "/static/assets/documentation/ai_assistant/build_with_ai.webp"
  - "/static/assets/documentation/ai_assistant/build_with_ai2.webp"
  - "/static/assets/documentation/ai_assistant/build_with_ai3.webp"
last_updated: "2026-12-06"
---
# Build with AI

Describe a workflow in everyday language and let Ruzivoflow place nodes for you.

![Screenshot of Build with AI (1)](/static/assets/documentation/ai_assistant/build_with_ai.webp)

![Screenshot of Build with AI (2)](/static/assets/documentation/ai_assistant/build_with_ai2.webp)

![Screenshot of Build with AI (3)](/static/assets/documentation/ai_assistant/build_with_ai3.webp)

## Where to find it

Open a workflow. In the left library, under the miscellaneous area, use the AI prompt (“Describe what you want…”). You can also attach a Document (like a JSON, CSV, or Excel file) so the assistant reads a preview of it first — the same way a **Read JSON**, **Read CSV**, or **Read Excel** node would — before it plans the workflow.

## A worked example

1. **Attach a file and prompt** — attach a document (for example `support_tickets`) and describe what you want, like "What are the main causes of slow responses?"
2. **Review the analysis report** — the assistant explains its plan step by step (reading the file, converting types, aggregating by category and priority, visualizing results) before touching the canvas.
3. **Get a generated node graph** — the assistant adds the matching nodes and connections to the canvas for you, ready to open and Apply.

## How to use it

1. Write a clear goal in one or two sentences.
2. Optionally attach the Excel/CSV/JSON files you care about.
3. Send the prompt and wait for the canvas to update.
4. Open each new node, review settings, and click **Apply** where needed.

## Example prompt

> **Tip:** “Load my sales Excel file, remove duplicates, group revenue by month, create a bar chart, and export the table to CSV.”

## What to expect

- AI suggests nodes that exist in your library—it cannot invent removed features.
- Always verify previews; treat AI as a starting point.
- Complex flows may need a second prompt or manual edits.
