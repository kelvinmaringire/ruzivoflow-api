"""Default CMS marketing content seeded from the frontend pricing-store."""
from __future__ import annotations

import uuid


def _block(block_type: str, value: dict) -> dict:
    return {"type": block_type, "value": value, "id": str(uuid.uuid4())}


DEFAULT_PRICING_PAGE = {
    "pageTitle": "Pricing",
    "pageTagline": "Start free. Scale when you need more power.",
    "pageSubtitle": (
        "Build visual data workflows with the same node editor across Starter, Pro, and Enterprise. "
        "Pick a plan that matches how you load, transform, chart, and ship data."
    ),
    "currency": "ZAR",
    "currencySymbol": "R",
    # yearlyDiscountPercent is not set here — PricingPage.save() derives it from the
    # highlighted plan's monthly vs. yearly price (see DEFAULT_PLAN_CARDS below).
    "comparisonNote": (
        "Starter includes up to 5 workflows plus all data manipulation, visualization, and ML nodes. "
        "Pro adds unlimited workflows, Miscellaneous nodes (Python, Rest API, Fuzzy Join, Save Code, Scheduler), "
        "and the AI assistant for creating nodes. Enterprise includes both plus deployment and support controls."
    ),
    "faqsTitle": "Frequently asked questions",
    "bottomCtaTitle": "Ready to build a workflow?",
    "bottomCtaText": (
        "Open the node editor, connect Read → Transform → Chart → Export, "
        "and ship results without writing boilerplate."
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
            "badge": "",
            "highlighted": False,
            "description": "For individuals exploring visual data workflows.",
            "price": {"monthly": 0, "yearly": 0},
            "priceLabel": {"monthly": "Free", "yearly": "Free"},
            "cta": {
                "label": "Get started",
                "kind": "outline",
                "to_name": "register",
                "action": "",
                "message": "",
            },
            "features": [
                {"text": "Up to 5 workflows", "included": True},
                {"text": "All data manipulation nodes", "included": True},
                {"text": "All visualization / chart nodes", "included": True},
                {"text": "All machine learning nodes", "included": True},
                {"text": "Local export via Save File", "included": True},
                {"text": "Community documentation", "included": True},
                {
                    "text": "Miscellaneous nodes (Python, Rest API, Fuzzy Join, Save Code, Scheduler)",
                    "included": False,
                },
                {"text": "AI assistant for creating nodes", "included": False},
            ],
        },
    ),
    _block(
        "plan",
        {
            "id": "pro",
            "name": "Pro",
            "badge": "Most popular",
            "highlighted": True,
            "description": "For builders who need the full node library and unlimited workflows.",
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
                {"text": "Python Code & Rest API nodes", "included": True},
                {"text": "Fuzzy Join, Save Code & Scheduler", "included": True},
                {"text": "AI assistant to help create nodes", "included": True},
                {"text": "Priority email support", "included": True},
                {"text": "SSO & private infrastructure", "included": False},
            ],
        },
    ),
    _block(
        "plan",
        {
            "id": "enterprise",
            "name": "Enterprise",
            "badge": "",
            "highlighted": False,
            "description": "For teams that need control, security, and dedicated support.",
            "price": {"monthly": None, "yearly": None},
            "priceLabel": {"monthly": "Contact us", "yearly": "Contact us"},
            "cta": {
                "label": "Talk to sales",
                "kind": "outline",
                "to_name": "",
                "action": "tawk",
                "message": (
                    "Hi — I'm interested in the Enterprise plan and would like to talk about a demo."
                ),
            },
            "features": [
                {"text": "Everything in Starter & Pro", "included": True},
                {"text": "Custom deployment options", "included": True},
                {"text": "Private / on-prem infrastructure", "included": True},
                {"text": "SSO & advanced access controls", "included": True},
                {"text": "Usage analytics & audit logs", "included": True},
                {"text": "Dedicated onboarding", "included": True},
                {"text": "SLA & priority support", "included": True},
                {"text": "Custom node / integration requests", "included": True},
            ],
        },
    ),
]


DEFAULT_FAQS = [
    _block(
        "faq",
        {
            "id": "free-now",
            "question": "Is Ruzivoflow free right now?",
            "answer": (
                "Yes — while we grow, you can use the product freely. This page shows the plan "
                "structure we will use when paid tiers launch. Prices are demo values."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "yearly",
            "question": "How does yearly billing work?",
            "answer": (
                "Yearly billing is charged per month equivalent at a discount versus monthly. "
                "You can switch intervals anytime before checkout goes live."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "upgrade",
            "question": "Can I upgrade from Starter to Pro later?",
            "answer": (
                "Yes. Your workflows and documents stay with your account. Upgrading unlocks "
                "unlimited workflows, Miscellaneous nodes (Python, Rest API, Fuzzy Join, Save Code), "
                "and the AI assistant."
            ),
        },
    ),
    _block(
        "faq",
        {
            "id": "enterprise",
            "question": "What does Enterprise include?",
            "answer": (
                "Enterprise includes everything in Starter and Pro, plus private deployment, SSO, "
                "and a dedicated support path. Contact us for a quote."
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
            "label": "Dashboard",
            "icon": "dashboard",
            "href": "/dashboard",
            "kind": "accent",
            "audience": "authenticated",
        },
    ),
    _block(
        "button",
        {
            "label": "Create account",
            "icon": "rocket_launch",
            "href": "/auth/register",
            "kind": "primary",
            "audience": "anonymous",
        },
    ),
    _block(
        "button",
        {
            "label": "Read documentation",
            "icon": "school",
            "href": "/documentation",
            "kind": "outline",
            "audience": "all",
        },
    ),
]
