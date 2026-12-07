---
title: "Introduction"
description: "What Ruzivoflow is in plain terms — and how one workflow takes over the report your team rebuilds and sends out every week."
section: "getting-started"
section_title: "Getting Started"
slug: "introduction"
order: 1
doc_type: "guide"
url: "/documentation/getting-started/introduction/"
images:
  - "/static/assets/documentation/ruzivoflow.webp"
last_updated: "2026-12-06"
---
# Introduction

What Ruzivoflow is in plain terms — and how one workflow takes over the report your team rebuilds and sends out every week.

![Screenshot of Introduction](/static/assets/documentation/ruzivoflow.webp)

## What is Ruzivoflow?

Ruzivoflow automates recurring reports. Instead of opening the same files, cleaning the same columns and rebuilding the same pack every week, you lay the steps out on a canvas once — and after that it runs on a click, or on a schedule, and sends the finished report itself.

Each block does one job: read a file (CSV, JSON, Excel); pull rows from a database or an online system; clean and filter; combine sources; total things up by month, branch or rep; draw the chart; produce a PDF or Word report; email it to whoever needs it.

The last three blocks are the point. **Report**, **Send Mail** and **Scheduler** are what turn a set of steps into something that arrives on its own, on a deadline, without anybody preparing it.

You describe the process the same way you would explain it to a colleague, and it is saved as a workflow you can open, change and run again on next month's data.

If you are technical, the same canvas gives you SQL, HTTP APIs, custom Python, machine learning and text analysis where you want them — and any workflow can be exported as a Python script or a Jupyter notebook, so nothing you build is trapped in here.

## Does this sound familiar?

Ruzivoflow exists for everything that happens between the raw file and the report landing in someone's inbox.

- Copying data from one file into another, every week.
- Cleaning the same columns — dates, duplicates, inconsistent names — before anyone can trust the numbers.
- Combining one file per branch, per rep or per month into a single view.
- Reconciling two systems by hand, where the references never quite match, and chasing the differences.
- Rebuilding the same charts and the same management pack from scratch.
- Exporting, attaching and emailing the same report every Monday morning.

> **Tip:** If you can describe the steps you take by hand, you can build them here — and hand them over, because the process ends up on screen instead of in one person's head.

## Where your current tools fit in

Ruzivoflow does not replace the tools you already use. It fills the gap between them.

**Excel** is still the best place to look at data and work with it by hand, and it is usually where your data starts. Ruzivoflow does not compete with the spreadsheet — it takes over the *ritual* of rebuilding the same spreadsheet every week.

**Dashboard tools** like Power BI answer "what is happening — let me explore." They are built for someone sitting in front of a screen, slicing and drilling. Ruzivoflow answers a different question: "prepare this, work it out, and send it." Its output is not a dashboard you log into. It is a finished document that lands in an inbox on a schedule, whether or not anyone feels like exploring anything.

So the part Ruzivoflow takes over is the part you **repeat**: the same opening, cleaning, combining, calculating and formatting, done identically every time, then delivered. Your data goes in as it comes, and results come back out as CSV, JSON, a workbook, a PDF or a Word document — or straight into someone's inbox.

## The four ideas behind it

That is all the vocabulary you need to get started:

- **Workflow** — One named process, for example "Weekly sales pack". It holds all the steps and how they are joined up.
- **Node** — One step in that process (Read CSV, Cleaning, Aggregation, Bar Chart, Report, Send Mail).
- **Connection** — A line from one node’s right (output) port to the next node’s left (input) port. Data flows left → right, in the order the work happens.
- **Panel** — The settings window that opens when you double-click a node. Use its **Apply** button to run that step and see the result.

## What businesses build with it

Almost every workflow here is a report that used to be somebody's recurring job:

- A weekly sales pack: read the export, clean it, total by rep and region, chart it, email the PDF every Monday at 07:00.
- Branch or store consolidation: combine one file per location into a single monthly view, on the first of the month.
- A reconciliation: compare two sources, match references that do not quite agree, and send only the exceptions to whoever has to fix them.
- A month-end management report generated as PDF or Word, on a schedule, with no one preparing it.
- A live check on a system through its API, so the numbers come from the source rather than a re-export.
- And when you need it: forecasting, grouping similar customers, reading free text from tickets or reviews, or a step of custom Python.

## AI that builds it for you

If you would rather not start from a blank canvas, describe the job instead. Attach your file and say what you want in plain English — for example, “load this file, remove duplicate rows, total sales by month, make a bar chart and export to CSV” — and the assistant places the steps and connections on the canvas for you.

In the **Python Code** node, the assistant can also write the code for a step nothing standard covers. You always review it before it runs.

> **Tip:** AI is a helper, not a replacement for checking your numbers. Open each node and confirm the table or chart looks right before you send anything out.

## Where to go next

Pick a path that fits how you like to learn:

- [Quick Start](/documentation/getting-started/quick-start/)
- [Workflows & Canvas](/documentation/user-guide/workflows/)
- [Build with AI](/documentation/ai-assistant/build-with-ai/)
- [Your First Pipeline (tutorial)](/documentation/tutorials/first-pipeline/)
- [Node Reference](/documentation/node-reference/)
