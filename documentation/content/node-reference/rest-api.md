---
title: "Rest API"
description: "Send upstream table rows to an HTTP endpoint (POST, PUT, PATCH, or DELETE)."
section: "node-reference"
section_title: "Node Reference"
slug: "rest-api"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 102
node_type: "targetAnchor"
aliases:
  - "rest_api"
  - "REST_API"
url: "/documentation/node-reference/rest-api/"
images:
  - "/static/assets/documentation/miscellaneous/rest_api.webp"
last_updated: "2026-12-06"
---
# Rest API

Send upstream table rows to an HTTP endpoint (POST, PUT, PATCH, or DELETE).

**Category:** Miscellaneous · **Ports:** Input only (left-side port)

![Screenshot of the Rest API node](/static/assets/documentation/miscellaneous/rest_api.webp)

## In plain terms

This is the opposite direction from **Get API**: instead of pulling data in, **Rest API** pushes your table's rows out to another system over the internet — for example, sending processed leads to a CRM, or forwarding cleaned records to a webhook.

Each row in your upstream table typically becomes one request sent to the destination URL. Test with a small, filtered table first before sending your full dataset, since this step has real effects on the receiving system.

## When to use

Push cleaned or transformed data to another system, webhook, or backend.

## Inputs

One upstream table.

## Outputs

The HTTP response shown in the panel.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Method | `method` | string (POST, PUT, PATCH, or DELETE) | Yes |  | The HTTP method used to send the upstream rows. |
| URL | `url` | string | Yes |  | Where to send the request. |
| Authentication | `auth` | object ({type, and fields for the chosen type}) | No | { type: 'none' } | How to authenticate the request: none, bearer token, basic, API key, or OAuth (with its own authorize/token URLs). |
| Headers | `headers` | array of {key, value} pairs | No | none | Optional headers such as auth tokens. |
| Query parameters | `queryParams` | array of {key, value} pairs | No | none | Optional URL query parameters. |
| Body shape | `upstream_body_format` | string (object or array) | No | array | Whether upstream rows are sent as a JSON array, or as one object per request. |

## How to configure

1. Connect the table to send.
2. Set method, URL, and headers.
3. Click **Apply request**.

## Example workflow

```text
Read CSV → Filter → Rest API
```

## Tips

- Test with a small filtered table first.
