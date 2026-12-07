---
title: "Quick Start"
description: "Go from an empty account to a small working workflow in a few minutes."
section: "getting-started"
section_title: "Getting Started"
slug: "quick-start"
order: 2
doc_type: "guide"
url: "/documentation/getting-started/quick-start/"
last_updated: "2026-12-06"
---
# Quick Start

Go from an empty account to a small working workflow in a few minutes.

## Before you start

Log in to a Ruzivoflow account — you can read this documentation without one, but creating workflows, uploading documents, and running nodes requires sign-in. For file-based flows, upload a CSV, Excel (`.xlsx` / `.xls`), or JSON file under **Dashboard → Documents** first; Read nodes only list files you own.

> **Note:** The workflow canvas is desktop only — it does not work on phones or tablets. You can read this documentation on any device, but to create or edit workflows, sign in from a laptop or desktop computer using a modern browser: Chrome, Firefox, Safari, or Edge.

## Where you can work

- **Web** — Full site with homepage, dashboard, and workflows.
- **Desktop app** — Editor-focused Electron app with the same workflows, documents, and documentation.

## Build your first workflow

1. Open **Workflows**, create a workflow with a name, then open it.
2. From the library on the left, drag **Read CSV** (or Read Excel / Read JSON) onto the canvas.
3. Double-click the node, pick a file from Documents, and click **Apply CSV** (or the matching Apply button).
4. Drag **Schema Editor** onto the canvas. Connect Read CSV’s **right** port to Schema Editor’s **left** port.
5. Open Schema Editor, make a small change if you want, then click **Apply schema**.
6. Add **Save File**, connect Schema Editor to Save File, choose an export format, and click **Apply save**.

## Check that it worked

After each **Apply**, the panel shows a table preview or result. Scroll the preview and confirm row counts look right before exporting.

> **Tip:** You can also press **Run** on the top toolbar to run connected steps in order, once each node is configured.

## Next steps

- [Workflows & Canvas](/documentation/user-guide/workflows/)
- [Build with AI](/documentation/ai-assistant/build-with-ai/)
- [Your First Pipeline](/documentation/tutorials/first-pipeline/)
