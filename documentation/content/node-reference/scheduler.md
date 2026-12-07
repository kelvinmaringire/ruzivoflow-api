---
title: "Scheduler"
description: "Run this workflow automatically on a recurring schedule."
section: "node-reference"
section_title: "Node Reference"
slug: "scheduler"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 142
node_type: "targetAnchor"
aliases:
  - "scheduler"
url: "/documentation/node-reference/scheduler/"
images:
  - "/static/assets/documentation/miscellaneous/scheduler.webp"
last_updated: "2026-12-06"
---
# Scheduler

Run this workflow automatically on a recurring schedule.

**Category:** Miscellaneous · **Ports:** Input only (left-side port)

![Screenshot of the Scheduler node](/static/assets/documentation/miscellaneous/scheduler.webp)

## In plain terms

Instead of manually clicking Run every time you want fresh results, **Scheduler** lets a workflow run itself automatically — for example, every morning at 6am, or every hour. It's configured from the toolbar for the whole workflow, not as a node you drag onto the canvas.

Use the simple **Interval** option ("every X minutes/hours") for most cases, or an advanced **Cron expression** if you need a specific recurring pattern (like "every weekday at 9am").

## When to use

You want a workflow to re-run on its own (e.g. hourly or daily) instead of clicking Run each time.

## Inputs

None on the canvas — configured from the toolbar, applies to the whole workflow.

## Outputs

Scheduled runs update the workflow's results just like a manual Run.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Enabled | `enabled` | boolean | No | false | Turns the automatic schedule on or off. |
| Schedule type | `schedule_type` | string (interval or cron) | Yes |  | Run on a fixed interval, or on an advanced cron expression. |
| Interval | `interval_seconds` | integer (seconds) | No | none — only used in interval mode | How often to run: common presets are 5 min, 15 min, 1 hour, 6 hours, or 1 day, or a custom value of 60 seconds or more. |
| Cron expression | `cron` | string | No | none — only used in cron mode | Advanced schedule written as a standard cron expression. |
| Timezone | `timezone_name` | string (IANA timezone name) | No | UTC | Timezone used to evaluate the schedule. |

## How to configure

1. Open **Schedule** from the toolbar (not a canvas node you drag in).
2. Pick interval or cron, and set the timezone.
3. Save to activate automatic runs.

## Example workflow

```text
Read CSV → Aggregation → Save File, run daily via Scheduler
```

## Tips

- Scheduling may be limited on some plans — check Pricing if the option is locked.
