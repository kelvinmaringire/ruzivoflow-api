---
title: "Get API"
description: "Send a GET request like a simple API client and bring the response into the workflow."
section: "node-reference"
section_title: "Node Reference"
slug: "get-api"
doc_type: "node"
category: "Data"
category_order: 10
order: 8
node_type: "sourceAnchor"
aliases:
  - "get_api"
  - "API"
  - "api"
url: "/documentation/node-reference/get-api/"
images:
  - "/static/assets/documentation/data/get_api.webp"
last_updated: "2026-12-06"
---
# Get API

Send a GET request like a simple API client and bring the response into the workflow.

**Category:** Data · **Ports:** Output only (right-side port)

![Screenshot of the Get API node](/static/assets/documentation/data/get_api.webp)

## In plain terms

An API is a way for one piece of software to ask another for information over the internet — think of it as a very structured request-and-response conversation. **Get API** sends a request to a URL you provide and brings whatever data it gets back into your workflow, without you needing to write any code to do it.

Use this when your data lives behind a web service rather than in a file — for example, pulling live weather data, stock prices, or records from another system your company uses.

## When to use

You need to pull JSON or data from a URL without writing code.

## Inputs

None required on the canvas (source-style node).

## Outputs

Response content for review; use further steps when your setup supports it.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| URL | `url` | string | Yes |  | The endpoint to call. |
| Authentication | `auth` | object ({type, and fields for the chosen type}) | No | { type: 'none' } | How to authenticate the request: none, bearer token, basic (username/password), API key (header or query), or OAuth. |
| Headers | `headers` | array of {key, value} pairs | No | none | Optional HTTP headers to send with the request. |
| Query parameters | `queryParams` | array of {key, value} pairs | No | none | Optional URL query parameters. |

## How to configure

1. Enter the URL and any headers.
2. Click **Apply API**.
3. Inspect the response in the panel.

## Example workflow

```text
Get API → Python Code → Save File
```

## Tips

- For sending table rows outbound, use **Rest API** instead.
