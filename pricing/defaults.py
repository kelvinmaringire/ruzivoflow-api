"""Default CMS marketing content seeded from the frontend pricing-store."""
from __future__ import annotations

import uuid


def _block(block_type: str, value: dict) -> dict:
    return {"type": block_type, "value": value, "id": str(uuid.uuid4())}


DEFAULT_PRICING_PAGE = {
    "pageTitle": "Pricing",
    "pageTagline": "Start free. Pay when you automate more.",
    "pageSubtitle": (
        "Every plan uses the same visual builder. Automate your first report on Starter, "
        "then move up when you want it running on a schedule for the whole team."
    ),
    "currency": "ZAR",
    "currencySymbol": "R",
    # yearlyDiscountPercent is not set here — PricingPage.save() derives it from the
    # highlighted plan's monthly vs. yearly price (see DEFAULT_PLAN_CARDS below).
    "comparisonNote": (
        "Starter covers up to 5 automated workflows, with every step you need to read your "
        "files, clean and combine them, chart the result and produce a report. Pro removes "
        "the workflow limit and adds scheduled runs, live API connections, name matching for "
        "messy references, custom Python and the AI assistant. Enterprise adds deployment, "
        "security and support for larger organisations."
    ),
    "faqsTitle": "Questions businesses ask us",
    "bottomCtaTitle": "Automate your first report this week",
    "bottomCtaText": (
        "Bring the report your team rebuilds every week. Build the process once, "
        "then let it run."
    ),
    # heroImage is intentionally omitted: it's a Wagtail Image FK, not a plain value,
    # so there's no file to seed from a migration. Upload it once via the page chooser
    # in Wagtail admin — the frontend falls back to its bundled illustration until then.
}


DEFAULT_PLAN_CARDS = [
    _block(
        "plan",
        {
            "id": "starter",
            "name": "Starter",
            "icon": "table_view",
            "badge": "",
            "highlighted": False,
            "description": "For one person automating the reports they prepare by hand.",
            "price": {"monthly": 0, "yearly": 0},
            "priceLabel": {"monthly": "Free", "yearly": "Free"},
            "cta": {
                "label": "Start free",
                "kind": "outline",
                "to_name": "register",
                "action": "",
                "message": "",
            },
            "features": [
                {"text": "Up to 5 automated workflows", "included": True},
                {"text": "Read the files you already have", "included": True},
                {"text": "Connect to SQL databases", "included": True},
                {"text": "Clean, combine and summarise your data", "included": True},
                {"text": "Charts, plus finished PDF or Word reports", "included": True},
                {"text": "Email results to your team", "included": True},
                {"text": "Run any workflow whenever you need it", "included": True},
                {"text": "Scheduled runs — set it and forget it", "included": False},
                {"text": "Live API connections and custom Python", "included": False},
                {"text": "AI assistant that builds the workflow for you", "included": False},
            ],
        },
    ),
    _block(
        "plan",
        {
            "id": "pro",
            "name": "Pro",
            "icon": "schedule",
            "badge": "Most popular",
            "highlighted": True,
            "description": "For teams that want the work running on its own, every week.",
            "price": {"monthly": 300, "yearly": 200},
            "priceLabel": {"monthly": "", "yearly": ""},
            "cta": {
                "label": "Start Pro",
                "kind": "primary",
                "to_name": "register",
                "action": "",
                "message": "",
            },
            "features": [
                {"text": "Everything in Starter", "included": True},
                {"text": "Unlimited workflows", "included": True},
                {"text": "Scheduled runs — hourly, daily, weekly or month-end", "included": True},
                {"text": "Pull from online systems and APIs", "included": True},
                {"text": "Match messy names and references", "included": True},
                {"text": "Custom Python for the steps nothing else covers", "included": True},
                {"text": "Export a workflow as Python or a notebook", "included": True},
                {"text": "AI assistant that builds workflows from a description", "included": True},
                {"text": "Priority email support", "included": True},
                {"text": "SSO and private infrastructure", "included": False},
            ],
        },
    ),
    _block(
        "plan",
        {
            "id": "enterprise",
            "name": "Enterprise",
            "icon": "apartment",
            "badge": "",
            "highlighted": False,
            "description": (
                "For organisations with security, deployment and support requirements."
            ),
            "price": {"monthly": None, "yearly": None},
            "priceLabel": {"monthly": "Let's talk", "yearly": "Let's talk"},
            "cta": {
                "label": "Talk to us",
                "kind": "outline",
                "to_name": "",
                "action": "tawk",
                "message": (
                    "Hi — we have reports we prepare manually every week and I'd like to "
                    "talk about automating them."
                ),
            },
            "features": [
                {"text": "Everything in Starter & Pro", "included": True},
                {"text": "Private or on-premise deployment", "included": True},
                {"text": "SSO and advanced access control", "included": True},
                {"text": "Usage analytics and audit logs", "included": True},
                {"text": "Onboarding — we build your first workflows with you", "included": True},
                {"text": "SLA and priority support", "included": True},
                {"text": "Custom steps and integrations on request", "included": True},
            ],
        },
    ),
]


DEFAULT_FAQS = [
    _block(
        "faq",
        {
            "id": "no-code",
            "icon": "school",
            "question": "Do I need to know how to code?",
            "answer": (
                "No. You build the process by dragging steps onto a canvas and connecting "
                "them, in the same order you would describe the job to a colleague. Python "
                "is there for the rare step nothing else covers, and it is optional — most "
                "workflows never use it."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "excel",
            "icon": "table_view",
            "question": "Does this replace the tools we use now?",
            "answer": (
                "No — it works alongside them. Excel is still the best place to look at "
                "data and work with it by hand, and your other systems keep doing their "
                "job. Ruzivoflow takes over the part you repeat: opening the same files, "
                "cleaning the same columns and rebuilding the same report every week. "
                "Data goes in as it is, and results come back out as CSV, JSON, a "
                "workbook, a PDF or a Word document."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "sources",
            "icon": "storage",
            "question": "What files and systems can it read?",
            "answer": (
                "Excel workbooks, CSV and JSON files, SQL databases, and online systems "
                "with an API. Files live in your Documents area, and the same workflow "
                "re-runs on next month's file without being rebuilt."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "setup-time",
            "icon": "timer",
            "question": "How long does it take to set up a report?",
            "answer": (
                "A straightforward weekly report is usually an afternoon the first time, "
                "because you are writing down the steps you already do. After that it runs "
                "in one click, or on a schedule."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "who-uses-it",
            "icon": "groups",
            "question": "Who in my business would use it?",
            "answer": (
                "The person who prepares the report today. If they can put it together by "
                "hand, they can build it here — and it stops being locked in their head, because "
                "every step is visible on the canvas for someone else to pick up."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "changes",
            "icon": "edit",
            "question": "What happens when the report changes?",
            "answer": (
                "Open the workflow, change that one step, and run it again. Nothing is "
                "rebuilt from scratch, and the rest of the process is untouched."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "data-safety",
            "icon": "lock",
            "question": "Where does my data live?",
            "answer": (
                "Files you upload and the results of your runs stay on your own account and "
                "are only visible to you. Enterprise customers can run Ruzivoflow on their "
                "own infrastructure if data may not leave the building."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "free-now",
            "icon": "volunteer_activism",
            "question": "Is Ruzivoflow free right now?",
            "answer": (
                "Yes — while we grow, you can use the product freely. This page shows the "
                "plan structure we will use when paid plans launch, and the prices are "
                "indicative."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "yearly",
            "icon": "calendar_month",
            "question": "How does yearly billing work?",
            "answer": (
                "Yearly billing works out cheaper per month than paying monthly. You can "
                "switch between the two at any time before checkout goes live."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "upgrade",
            "icon": "upgrade",
            "question": "Can I start on Starter and upgrade later?",
            "answer": (
                "Yes. Your workflows and files stay with your account. Upgrading unlocks "
                "unlimited workflows, scheduled runs, API and Python steps, name matching "
                "and the AI assistant — nothing has to be rebuilt."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "enterprise",
            "icon": "apartment",
            "question": "What does Enterprise include?",
            "answer": (
                "Everything in Starter and Pro, plus private deployment, SSO, audit logs "
                "and a dedicated support path — and we build your first workflows with your "
                "team. Talk to us for a quote."
            ),
        },
    ),
]


# The buttons that close the page. They used to be hardcoded in PricingPage.vue,
# including which of them a signed-in visitor sees.
DEFAULT_BOTTOM_CTA_BUTTONS = [
    _block(
        "button",
        {
            "label": "Open my dashboard",
            "icon": "dashboard",
            "href": "/dashboard",
            "kind": "accent",
            "audience": "authenticated",
        },
    ),
    _block(
        "button",
        {
            "label": "Start free",
            "icon": "rocket_launch",
            "href": "/auth/register",
            "kind": "primary",
            "audience": "anonymous",
        },
    ),
    _block(
        "button",
        {
            "label": "See how it works",
            "icon": "school",
            "href": "/documentation",
            "kind": "outline",
            "audience": "all",
        },
    ),
]
