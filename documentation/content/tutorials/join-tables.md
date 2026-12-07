---
title: "Join Two Tables"
description: "Combine two related files with Merge, or fuzzy-match messy keys."
section: "tutorials"
section_title: "Tutorials"
slug: "join-tables"
order: 2
doc_type: "tutorial"
url: "/documentation/tutorials/join-tables/"
workflow: "Read JSON + Read JSON → Merge → Save File"
images:
  - "/static/assets/documentation/tutorials/join_two_tables.webp"
last_updated: "2026-12-06"
---
# Join Two Tables

Combine two related files with Merge, or fuzzy-match messy keys.

**Example workflow:** `Read JSON + Read JSON → Merge → Save File`

![Screenshot of Join Two Tables](/static/assets/documentation/tutorials/join_two_tables.webp)

## Exact join with Merge

1. Add two **Read JSON** (or CSV/Excel) nodes and Apply each file.
2. Add **Merge**. Connect both Read nodes into Merge (two inputs).
3. Choose join keys and join type, then **Apply join**.
4. Optional: **Save File** to export the combined table.

## Fuzzy Join when labels do not match exactly

Use **Fuzzy Join** when names almost match (typos, extra words). Set the **matching threshold** so similar keys link—then Apply. Exact equality joins still belong in **Merge**.

> **Tip:** Fuzzy Join and Merge both need two upstream tables connected before Apply.

## Nodes used

- [Read JSON](/documentation/node-reference/read-json/)
- [Merge](/documentation/node-reference/merge/)
- [Fuzzy Join](/documentation/node-reference/fuzzy-join/)
- [Save File](/documentation/node-reference/save-file/)
