---
title: "Workflows & Canvas"
description: "Create workflows, use the library, connect nodes, and manage the canvas."
section: "user-guide"
section_title: "User Guide"
slug: "workflows"
order: 1
doc_type: "guide"
url: "/documentation/user-guide/workflows/"
images:
  - "/static/assets/documentation/create_or_open_a_workflow.webp"
  - "/static/assets/documentation/node_library.webp"
  - "/static/assets/documentation/connection_ports.webp"
  - "/static/assets/documentation/desktop_only.webp"
last_updated: "2026-12-06"
---
# Workflows & Canvas

Create workflows, use the library, connect nodes, and manage the canvas.

## Create or open a workflow

1. Go to **Workflows** on the dashboard.
2. Add a workflow with a name and optional description.
3. Open it to load the canvas with any saved nodes and connections.

![Screenshot: Workflows & Canvas — Create or open a workflow](/static/assets/documentation/create_or_open_a_workflow.webp)

## Node library

The left library lists nodes by category (data, charts, machine learning, and more). Drag a node onto the canvas to add it. Right-click a node for **Open**, **Rename**, **Duplicate**, or **Delete**.

![Screenshot: Workflows & Canvas — Node library](/static/assets/documentation/node_library.webp)

## Connection ports

Orange dots on the sides of a node are connection ports.

- **Right port** — output: data leaves the node here.
- **Left port** — input: data enters the node here.
- Always connect **right → left** (upstream to downstream).
- **Merge**, **Fuzzy Join**, and **Predict** need **two** incoming connections.

> **Tip:** If a transform looks empty, check that you connected an upstream node and clicked **Apply** on that upstream step first.

![Screenshot: Workflows & Canvas — Connection ports](/static/assets/documentation/connection_ports.webp)

## Canvas interactions

- **Double-click** or **right-click → Open** — open the node panel.
- **Drag** from a right port to a left port to connect.
- **Pan / zoom** — use the canvas controls on desktop.
- Toolbar **Code** — export the workflow as Python or a Jupyter notebook.

## Desktop only

> **Warning:** The workflow canvas does not work on phones or tablets — the node editor and workflow management are desktop only. You can read this documentation on mobile, but to build or edit a workflow, switch to a laptop or desktop browser.

![Screenshot: Workflows & Canvas — Desktop only](/static/assets/documentation/desktop_only.webp)
