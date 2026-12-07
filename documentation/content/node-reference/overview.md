---
title: "Node Reference"
description: "Every node available on the Ruzivoflow canvas, grouped by category, with links to each node page."
section: "node-reference"
section_title: "Node Reference"
slug: "overview"
order: 1
doc_type: "guide"
url: "/documentation/node-reference/"
last_updated: "2026-12-06"
---
# Node Reference

Every node you can place on the Ruzivoflow canvas, grouped by library category. Each node page explains when to use the node, what it takes in and gives out, every setting, how to configure it and an example workflow.

## Data

- [Read JSON](/documentation/node-reference/read-json/) — Load a JSON file and turn it into a workable table when possible.
- [Read CSV](/documentation/node-reference/read-csv/) — Load a CSV file from Documents into your workflow as a table you can preview.
- [Read Excel](/documentation/node-reference/read-excel/) — Load an Excel workbook (.xlsx / .xls) from Documents as a table.
- [Read SQL](/documentation/node-reference/read-sql/) — Connect to a PostgreSQL or MySQL database and load the result of a query as a table.
- [Get API](/documentation/node-reference/get-api/) — Send a GET request like a simple API client and bring the response into the workflow.
- [Inspect](/documentation/node-reference/inspect/) — Read-only profile of your table: shape, types, missing values, and quality hints.
- [Flatten](/documentation/node-reference/flatten/) — Turn nested list columns into one row per list item.
- [Merge](/documentation/node-reference/merge/) — Join two tables on matching keys (like a spreadsheet VLOOKUP or SQL join).
- [Cleaning](/documentation/node-reference/cleaning/) — Fix common data-quality issues: duplicates, missing values, text cleanup, outliers, and more.
- [Schema Editor](/documentation/node-reference/schema-editor/) — Rename, drop, reorder, cast, sort, or calculate columns.
- [Filter](/documentation/node-reference/filter/) — Keep only the rows that match your conditions.
- [Aggregation](/documentation/node-reference/aggregation/) — Group rows and summarize them (totals, counts, averages) with optional pivot.
- [Save File](/documentation/node-reference/save-file/) — Export the current table as CSV, Excel, or JSON.

## Visualization

- [Bar Chart](/documentation/node-reference/bar-chart/) — Interactive bar chart from table columns.
- [Line Chart](/documentation/node-reference/line-chart/) — Interactive line chart for trends over a continuous axis.
- [Scatter Plot](/documentation/node-reference/scatter-plot/) — Scatter chart for relationships between two numeric columns.
- [Pie Chart](/documentation/node-reference/pie-chart/) — Pie or donut chart for part-to-whole breakdowns.
- [Heatmap](/documentation/node-reference/heatmap/) — Color grid for intensity across two dimensions.
- [Time Series](/documentation/node-reference/time-series/) — Multi-series time chart with range controls.
- [Box Plot](/documentation/node-reference/box-plot/) — Box-and-whisker view of spread and outliers.
- [Treemap](/documentation/node-reference/treemap/) — Hierarchical rectangles sized by value.

## Machine Learning

- [Split Data](/documentation/node-reference/split-data/) — Split a table into train and test sets for modeling.
- [Feature Select](/documentation/node-reference/feature-select/) — Choose the target and feature columns for modeling.
- [Preprocess](/documentation/node-reference/preprocess/) — Encode and scale features so models can train cleanly.
- [Train](/documentation/node-reference/train/) — Train a LightGBM classifier or regressor.
- [Evaluation](/documentation/node-reference/evaluation/) — Score the trained model on holdout data.
- [Predict](/documentation/node-reference/predict/) — Apply a trained/evaluated model to a new table of rows.
- [Clustering](/documentation/node-reference/clustering/) — Group similar rows without labels (K-Means, DBSCAN, hierarchical, or BIRCH).
- [Feature Rank](/documentation/node-reference/feature-rank/) — Show which features mattered most to the trained model.

## Text AI

- [Entity Recognition](/documentation/node-reference/entity-recognition/) — Pull the names out of the text — people, organisations, places, dates, money.
- [Save Document](/documentation/node-reference/save-document/) — Turn a table of text back into a document you can open — text, PDF or Word.
- [Sentiment Analysis](/documentation/node-reference/sentiment-analysis/) — Score how positive or negative each row reads — reviews, tickets, survey answers, social posts.
- [Similarity Search](/documentation/node-reference/similarity-search/) — Find the rows that mean the same thing as your query, however differently they are worded.
- [Text Classification](/documentation/node-reference/text-classification/) — Sort text into categories you define — routing, triage, tagging — with no language model involved.
- [Text Cleaner](/documentation/node-reference/text-cleaner/) — Strip the noise out of text — HTML, links, emojis, punctuation, stopwords — before anything else reads it.
- [Text Embedding](/documentation/node-reference/text-embedding/) — Turn text into vectors so rows can be compared by meaning rather than by wording.
- [Text Loader](/documentation/node-reference/text-loader/) — Turn a text, PDF or Word document into a table of text you can work with.
- [Tokenizer](/documentation/node-reference/tokenizer/) — Break text into tokens — words, sentences, subwords or characters.

## Miscellaneous

- [Python Code](/documentation/node-reference/python-code/) — Run custom Python on the upstream table when built-in nodes are not enough.
- [Rest API](/documentation/node-reference/rest-api/) — Send upstream table rows to an HTTP endpoint (POST, PUT, PATCH, or DELETE).
- [Condition Router](/documentation/node-reference/condition-router/) — Branch the workflow Yes / No based on a column rule.
- [Fuzzy Join](/documentation/node-reference/fuzzy-join/) — Link rows across two tables when text keys are similar but not identical.
- [Write SQL](/documentation/node-reference/write-sql/) — Write your table into a PostgreSQL or MySQL table, then read the whole table back.
- [Save Code](/documentation/node-reference/save-code/) — Export the current workflow graph as a downloadable Python script or Jupyter notebook.
- [Scheduler](/documentation/node-reference/scheduler/) — Run this workflow automatically on a recurring schedule.
- [AI Assistant](/documentation/node-reference/ai-assistant/) — Describe the workflow you want in plain English — or attach a file and ask — and let it build or extend the graph for you.
- [Report](/documentation/node-reference/report/) — Turn the whole workflow into a finished PDF or Word report — charts, tables, findings and all.
- [Send Mail](/documentation/node-reference/send-mail/) — Email the previous node’s output — a report as its PDF, or a table as CSV, JSON or Excel.
