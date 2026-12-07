---
title: "Read SQL"
description: "Connect to a PostgreSQL or MySQL database and load the result of a query as a table."
section: "node-reference"
section_title: "Node Reference"
slug: "read-sql"
doc_type: "node"
category: "Data"
category_order: 10
order: 7
node_type: "sourceAnchor"
aliases:
  - "read_sql"
url: "/documentation/node-reference/read-sql/"
last_updated: "2026-12-06"
---
# Read SQL

Connect to a PostgreSQL or MySQL database and load the result of a query as a table.

**Category:** Data · **Ports:** Output only (right-side port)

## In plain terms

This node connects to a database the same way a database client (like pgAdmin or MySQL Workbench) would: you give it a host, port, database name, and login, then it runs a SQL query and turns the result into a table you can work with on the canvas.

Under the hood it builds a SQLAlchemy connection from those details and runs `pandas.read_sql()` — the same flow you'd write by hand in a Python script.

The query box accepts a full `SELECT` statement, or just a bare table name to pull everything from it.

## When to use

Your data lives in a relational database rather than a file — pull rows straight from a table or a custom query.

## Inputs

None — this is usually a starting node.

## Outputs

After **Apply SQL**, you get a table preview and basic stats (rows, columns, column names) for downstream nodes.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Database Type | `db_type` | string (postgresql \| mysql) | Yes | postgresql | Which database dialect to connect with. |
| Host | `host` | string | Yes |  | Server address — a bare hostname/IP (localhost, 192.168.1.100), a "host:port" pair (localhost:8000), or a full URL (https://ruzivoflow.com/). A port embedded here wins over the separate Port field. |
| Port | `port` | integer | No | 5432 (PostgreSQL) or 3306 (MySQL) | Auto-filled with the dialect default when you pick a database type, and stays editable for a non-standard port. |
| Database | `database` | string | Yes |  | Database/schema name. |
| Username | `username` | string | Yes |  | Database user. |
| Password | `password` | string | No | (empty) | Database user's password, stored as plain text on the node (same as this app's other credential fields, e.g. Get API's auth). |
| Table | `table` | string | No | (none) | A table to read in full, picked from the "Load Tables" list — an alternative to writing a query. Ignored when query is also set. |
| SQL Query | `query` | string | No | (none) | The SQL to run, e.g. `SELECT * FROM customers` — an alternative to Table. Takes priority over Table when both are set. Either Table or SQL Query is required. |

## How to configure

1. Open the node and choose a database type — Port fills in with that dialect's default automatically.
2. Fill in host, database, username, and password.
3. Click **Load Tables** and pick a table, or write a custom query in the SQL Query box.
4. Click **Apply SQL**.

## Example workflow

```text
Read SQL → Cleaning → Aggregation → Bar Chart
```

## Tips

- Port auto-fills from the database type (5432 for PostgreSQL, 3306 for MySQL) but stays editable for a non-standard port.
- Picking a table clears any typed query, and typing a query clears a picked table — only one is used.
- A connection or query failure shows an inline error in the panel instead of breaking the workflow run.
- Credentials are stored on the node like any other field — avoid using a database's admin/root account if you can use a scoped, read-only user instead.
