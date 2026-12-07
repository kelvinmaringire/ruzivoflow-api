---
title: "Python Code with AI"
description: "Generate pandas-friendly Python inside the Python Code node, then review and Apply."
section: "ai-assistant"
section_title: "AI Assistant"
slug: "python-with-ai"
order: 2
doc_type: "guide"
url: "/documentation/ai-assistant/python-with-ai/"
images:
  - "/static/assets/documentation/ai_assistant/python_code_with_ai.webp"
  - "/static/assets/documentation/ai_assistant/python_code_with_ai2.webp"
last_updated: "2026-12-06"
---
# Python Code with AI

Generate pandas-friendly Python inside the Python Code node, then review and Apply.

![Screenshot of Python Code with AI (1)](/static/assets/documentation/ai_assistant/python_code_with_ai.webp)

![Screenshot of Python Code with AI (2)](/static/assets/documentation/ai_assistant/python_code_with_ai2.webp)

## Overview

The **Python Code** node lets you write custom logic when no built-in node fits. It reads the upstream table and writes an output table. The built-in AI assistant can draft code from a short description.

The screenshots below show a small example: a **Read JSON** node feeding **Python Code** on the canvas, then the node's **AI Code Assistant** panel — type a request using `@` references to the input columns (for example "List `@customer_name` and their `@response_time_hours`"), click **Generate code**, and it writes the pandas code for you to review before **Apply**.

## Generate and run

1. Connect an upstream node that already has a table preview.
2. Open **Python Code** and describe what you want in the AI prompt.
3. Click generate, read the code carefully, and edit if needed.
4. Click **Apply** to run the script and refresh the preview.

## Tips

> **Warning:** Generated code can be wrong. Check logs and the output table before connecting more steps downstream.

## Related

- [Python Code](/documentation/node-reference/python-code/)
