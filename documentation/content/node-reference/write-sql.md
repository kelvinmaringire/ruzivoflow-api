---
title: "Write SQL"
description: "Write your table into a PostgreSQL or MySQL table, then read the whole table back."
section: "node-reference"
section_title: "Node Reference"
slug: "write-sql"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 110
node_type: "sourceTargetAnchor"
aliases:
  - "write_sql"
  - "WriteSQL"
url: "/documentation/node-reference/write-sql/"
last_updated: "2026-12-06"
---
# Write SQL

Write your table into a PostgreSQL or MySQL table, then read the whole table back.

**Category:** Miscellaneous · **Ports:** Input and output (left + right ports)

## In plain terms

This is **Read SQL** in reverse. Read SQL pulls rows out of a database; Write SQL pushes them back in.

Give it the same connection details, pick (or type) a destination table, and it inserts your upstream table's rows there — creating the table from your columns if it doesn't exist yet.

The part people find surprising at first: what comes *out* of this node is not the rows you just sent. It re-reads the destination table and hands the full table downstream, because after an append the interesting thing is usually the table as a whole, not tonight's batch. Turn that off if the table is huge.

This node changes real data in a real database. Nothing is written until you click **Write to Database** — saving settings, or switching the preview between 5 and 10 rows, never writes.

## When to use

The end of a pipeline should land in a database rather than a file — loading cleaned rows into a warehouse table, appending a nightly batch, or refreshing a reporting table.

## Inputs

One upstream table — the rows that get written.

## Outputs

By default the **whole destination table** after the write (so downstream nodes see it as it now stands, history included), plus a preview, stats, and how many rows this run wrote.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Database Type | `db_type` | string (postgresql \| mysql) | Yes | postgresql | Which database dialect to connect with. |
| Host | `host` | string | Yes |  | Server address — a bare hostname/IP (localhost, 192.168.1.100), a "host:port" pair (localhost:8000), or a full URL (https://ruzivoflow.com/). A port embedded here wins over the separate Port field. Parsed exactly like Read SQL's. |
| Port | `port` | integer | No | 5432 (PostgreSQL) or 3306 (MySQL) | Auto-filled with the dialect default when you pick a database type, and stays editable for a non-standard port. |
| Database | `database` | string | Yes |  | Database/schema name. |
| Username | `username` | string | Yes |  | Database user. Unlike Read SQL, a read-only user is not enough: this needs INSERT, plus CREATE for a table that doesn't exist yet, or DROP for the Replace mode. |
| Password | `password` | string | No | (empty) | Database user's password, stored as plain text on the node (same as this app's other credential fields). |
| Destination table | `table` | string | Yes |  | Where the rows go. Pick an existing table from the list after **Connect**, or type a new name — a table that doesn't exist yet is created from your upstream columns. |
| If the table already exists | `if_exists` | string (append \| replace \| fail) | No | append | **Append** adds your rows to what is already there. **Replace** drops the table and recreates it from the upstream columns — every existing row is lost. **Fail** writes nothing and shows an inline error. |
| Rows per batch | `chunksize` | integer | No | (all in one batch) | Split the write into batches of this many rows. Worth setting for a large table, to bound memory and statement size. |
| Pass the full destination table downstream | `return_full_table` | boolean | No | true | On: re-read the whole destination table after writing and pass that on. Off: pass only the rows just written — cheaper against a very large table. |
| Execute write | `execute_write` | boolean | No | false | Set automatically by the **Write to Database** button and by a workflow or scheduled run. It exists so that ordinary panel saves — which also run the node — can never quietly append your rows a second time. A node created any other way (e.g. by the AI assistant) must set it to true or it never writes anything. |

## How to configure

1. Connect an upstream node into this node's left port and run that step, so there are rows to write.
2. Open the node, choose a database type — Port fills in with that dialect's default automatically.
3. Fill in host, database, username, and password, then click **Connect** to list the tables.
4. Pick a destination table, or type a new name to have it created.
5. Choose what happens if the table already exists (Append is the default and the safe one).
6. Click **Write to Database**.

## Example workflow

```text
Read CSV → Cleaning → Write SQL → Bar Chart
```

## Tips

- Nothing is written until you click **Write to Database** — editing settings or toggling the preview row count is always safe.
- **Replace** is destructive: it drops the destination table before recreating it, so everything already in that table is gone. The panel asks you to confirm first.
- Writing to a table that doesn't exist yet creates it, with column types inferred from your upstream table — check them afterwards if the table is going to be long-lived.
- Because the node re-reads the destination table, the row count it reports downstream is the table's total, not what this run wrote. "Rows written" in the stats panel is that number.
- Pair it with **Read SQL** to round-trip: read a table, transform it, and write the result to a new table rather than overwriting the source.
- Credentials are stored on the node like any other field — use a user scoped to the one database you're writing to, not an admin/root account.
