---
title: "Send Data to an API"
description: "Push rows from a workflow to an HTTP endpoint with Rest API, or pull JSON with Get API."
section: "tutorials"
section_title: "Tutorials"
slug: "rest-api"
order: 5
doc_type: "tutorial"
url: "/documentation/tutorials/rest-api/"
workflow: "Get API → Schema Editor → Filter → Rest API"
images:
  - "/static/assets/documentation/tutorials/send_data_to_an_api.webp"
last_updated: "2026-12-06"
---
# Send Data to an API

Push rows from a workflow to an HTTP endpoint with Rest API, or pull JSON with Get API.

**Example workflow:** `Get API → Schema Editor → Filter → Rest API`

![Screenshot of Send Data to an API](/static/assets/documentation/tutorials/send_data_to_an_api.webp)

## Push rows with Rest API

1. Add **Get API**, set the source URL, and click **Apply API** to pull the data in (or start from Read CSV / Read Excel / Read JSON if you already have a file).
2. Add **Schema Editor**, connect it to the source node, and shape the columns into what the destination expects, then **Apply schema**.
3. Add **Filter**, connect it to Schema Editor, and keep only the rows you actually want to send, then **Apply filter**.
4. Add **Rest API**, connect it to Filter, set method (POST/PUT/PATCH/DELETE), URL, and headers as needed.
5. Click **Apply request** and check the response in the panel.

## Pull data with Get API

**Get API** is a standalone GET client. Configure the URL, Apply, and use the result further in the workflow when your setup supports it.

## Keep it fresh with Scheduler

> **Tip:** Data behind an API is always changing, so a one-time run goes stale fast. **Scheduler** is a great fit here — set it (from the toolbar) to re-run this whole workflow on an interval or cron schedule, so Get API keeps pulling fresh data and Rest API keeps pushing up-to-date rows without you clicking Run every time.

## Nodes used

- [Get API](/documentation/node-reference/get-api/)
- [Schema Editor](/documentation/node-reference/schema-editor/)
- [Filter](/documentation/node-reference/filter/)
- [Rest API](/documentation/node-reference/rest-api/)
- [Scheduler](/documentation/node-reference/scheduler/)
