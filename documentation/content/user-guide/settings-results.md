---
title: "How Settings & Results Work"
description: "What Ruzivoflow remembers when you configure a node, and what you see after Apply."
section: "user-guide"
section_title: "User Guide"
slug: "settings-results"
order: 4
doc_type: "guide"
url: "/documentation/user-guide/settings-results/"
last_updated: "2026-12-06"
---
# How Settings & Results Work

What Ruzivoflow remembers when you configure a node, and what you see after Apply.

## Settings

When you fill out a node panel—file picker, filters, chart axes, model options—those choices are saved with the node. Later visits restore the same settings so you do not start from scratch.

In the [Node Reference](/documentation/node-reference/), each node has a **Settings** list that explains the important fields in plain language.

## Results & previews

After you click **Apply**, Ruzivoflow returns a result for that node: usually a table preview, summary stats, a chart, or model output. Downstream nodes read those results when you connect them.

You do not need to know internal field names to use Ruzivoflow. Focus on the preview in the panel: if the table or chart looks right, move to the next step.

> **Note:** If a downstream node has nothing to show, run (Apply) the upstream node first, then reconnect or reopen the panel.

## Typical loop

1. Configure the node settings.
2. Click **Apply**.
3. Check the preview.
4. Connect the next node and repeat.
