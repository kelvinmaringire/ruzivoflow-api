---
title: "Time Series"
description: "Multi-series time chart with range controls."
section: "node-reference"
section_title: "Node Reference"
slug: "time-series"
doc_type: "node"
category: "Visualization"
category_order: 20
order: 50
node_type: "targetAnchor"
aliases:
  - "time_series"
  - "TimeSeries"
url: "/documentation/node-reference/time-series/"
images:
  - "/static/assets/documentation/visualization/time_series.webp"
last_updated: "2026-12-06"
---
# Time Series

Multi-series time chart with range controls.

**Category:** Visualization · **Ports:** Input only (left-side port)

![Screenshot of the Time Series node](/static/assets/documentation/visualization/time_series.webp)

## In plain terms

This is a more feature-rich version of **Line Chart**, purpose-built for time-based data. It plots one or more numeric measures against a date/time column, and adds interactive controls — like a zoomable range slider, or quick buttons to jump to "last month" or "last year" — that a plain line chart doesn't have.

Use it when you have an ongoing series of measurements over time (daily sales, sensor readings, website traffic) and want to explore trends interactively rather than viewing one fixed view.

## When to use

One date/time column and one or more metrics over time.

## Inputs

One upstream table.

## Outputs

Chart preview after **Apply time series**.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| Time | `x_column` | string (column name) | Yes |  | Date or datetime column. |
| Series | `y_columns` | array of strings (up to 12 column names) | Yes |  | One or more numeric metrics. |
| Theme | `theme` | string | No | plotly_dark | Visual theme for the chart. |
| Draw style | `mode` | string (lines, markers, or lines+markers) | No | lines | Whether points are connected with lines, shown as markers, or both. |
| Range slider | `rangeslider` | boolean | No | false | Adds a slider below the chart for zooming into a time range. |
| Range buttons | `rangeselector` | boolean | No | false | Adds quick-select buttons (e.g. 1m, 6m, 1y) above the chart. |
| Connect gaps | `connect_gaps` | boolean | No | false | When on, missing values are bridged instead of leaving a break in the line. |
| Range start | `x_range_start` | string (ISO date) | No | full range | Optional start date to limit the initial view. |
| Range end | `x_range_end` | string (ISO date) | No | full range | Optional end date to limit the initial view. |

## How to configure

1. Connect time-ordered data.
2. Pick time and value columns.
3. Click **Apply time series**.

## Example workflow

```text
Read CSV → Time Series
```

## Tips

- Ensure the time column parses as dates for smooth axes.
