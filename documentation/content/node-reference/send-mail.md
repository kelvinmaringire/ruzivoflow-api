---
title: "Send Mail"
description: "Email the previous node’s output — a report as its PDF, or a table as CSV, JSON or Excel."
section: "node-reference"
section_title: "Node Reference"
slug: "send-mail"
doc_type: "node"
category: "Miscellaneous"
category_order: 50
order: 999
aliases:
  - "send_mail"
  - "SendMail"
  - "send_email"
url: "/documentation/node-reference/send-mail/"
last_updated: "2026-12-06"
---
# Send Mail

Email the previous node’s output — a report as its PDF, or a table as CSV, JSON or Excel.

**Category:** Miscellaneous

## In plain terms

This is the node that gets your work out of Ruzivoflow and into someone’s inbox.

Wire it after whatever you want to send. If that is a **Report**, the PDF or Word file it generated is attached exactly as it was made. If it is a **table** — an aggregation, a filtered list, anything with rows — you choose how it goes out: CSV, JSON or Excel.

Write a subject and a message like you would in any mail client. You do not need to sign off: Ruzivoflow’s contact details and a “please do not reply” notice are added to the bottom of every message automatically.

The email arrives from **noreply@ruzivoflow.com**, not from your own address, and that mailbox is not monitored — which is exactly why the signature carries real contact details for anyone who needs to reply.

One thing to know before you use it: **nothing is sent when you save the panel**. Editing the subject, switching CSV to Excel, or fixing a typo never mails anyone. The email goes out only when you press **Send email** and confirm — or when the whole workflow runs. That is deliberate, because a sent email is the one thing in this editor you cannot undo.

## When to use

The result of a workflow needs to reach a person rather than a folder: mailing the monthly report to a client, sending a filtered exception list to whoever has to act on it, or notifying someone that a scheduled run finished.

## Inputs

One upstream node — either a **Report** (its generated document is attached as-is) or any **table** (serialized on the way out). Both connect into the same single port.

## Outputs

The upstream table, passed through unchanged, so a send can sit in the middle of a pipeline. When the upstream was a Report there is no table to pass on, so the node outputs a one-row **delivery receipt** instead — wire that into Save File to keep a send log.

## Settings

| Setting | Key | Type | Required | Default | Description |
| --- | --- | --- | --- | --- | --- |
| To | `to` | string | Yes | (none) | Recipient address, or several separated by commas. Names are ignored — just the addresses are used. |
| Cc | `cc` | string | No | (empty) | Copied recipients, comma separated. Everyone on the email sees these. |
| Bcc | `bcc` | string | No | (empty) | Blind-copied recipients, comma separated. They receive the email but are not shown to anyone else on it. |
| Subject | `subject` | string | Yes | (none) | The subject line. Pasted line breaks are folded into one line, because a header cannot span lines. |
| Message | `body` | string | No | (empty) | Your message. Sent as plain text with an HTML alternative, so it reads correctly in every mail client. It is treated as text, not markup — the Ruzivoflow signature is appended below it automatically. |
| Attach the upstream output | `attach_output` | boolean | No | true | On, the upstream report or table is attached. Turn it off to send a plain notification — “the nightly run finished” — with no file. |
| Format | `attachment_format` | string (csv \| json \| excel) | No | csv | How a **table** upstream is serialized, using the same pandas calls as Save File so the two never disagree about the file. Ignored when the upstream is a Report — that file is attached as the PDF or Word document it already is. |
| File name | `attachment_name` | string | No | the node id | Filename stem for a serialized table, without the extension. Ignored for a Report attachment, which keeps its own file name. |
| Send | `execute_send` | boolean | No | false | Set by the **Send email** button and by a workflow run. It exists because ordinary panel saves also run this node, and a delivered email cannot be recalled. A node created any other way (e.g. by the AI assistant) must set it to true or nothing is ever sent. |

## How to configure

1. Build the branch you want to send, and run it — a Report needs generating, a table needs its upstream node run.
2. Add a **Send Mail** node and connect that Report or table into its left port.
3. Fill in **To** and **Subject**, and write your message. Use **Add Cc / Bcc** if others need a copy.
4. For a table, pick CSV, JSON or Excel — or turn the attachment off to send just a message.
5. Press **Send email** and confirm the recipients in the dialog.

## Example workflow

```text
Read CSV → Cleaning → Aggregation → Report → Send Mail
```

## Tips

- Saving the panel never sends. Only the **Send email** button and a full workflow run do — and the button asks you to confirm the recipients first, because that is the mistake that cannot be taken back.
- In a workflow run, Send Mail runs **after** the Report that feeds it, so the attachment always exists before anything tries to send it. A Send Mail node with an empty **To** is skipped rather than failing the run.
- Recipients see **noreply@ruzivoflow.com**, never the Google account behind it, and replies are directed back to that same unmonitored address. The signature carries the real contact details for anyone who needs to reach you.
- Excel attachments are several times larger than the same data as CSV. Gmail caps a message at 25 MB — if a large export is refused, switch the format to CSV.
- Bcc is the right field for sending one report to a list of people who should not see each other’s addresses. The delivery receipt records how many were bcc’d, not who.
- Wire Save File after a Send Mail that follows a Report and you get a running send log — each row is one delivery, with the recipients, subject, attachment and timestamp.
- Pair it with the **Scheduler** for a report that mails itself: the scheduled run generates the document and sends it in the same pass.
