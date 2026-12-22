"""Default CMS content for the Services page, seeded by migration 0004.

Block-level defaults in streams.py only prefill a *new* block an editor adds in
the admin; they never populate the page itself. These constants are what the
page actually ships with.
"""
from __future__ import annotations

import uuid


def _block(block_type: str, value: dict) -> dict:
    return {"type": block_type, "value": value, "id": str(uuid.uuid4())}


DEFAULT_SERVICES_PAGE = {
    "heroEyebrow": "What we do",
    "pageTitle": "Services",
    "pageTagline": "Software built around how your business actually works.",
    "pageSubtitle": (
        "From web and mobile applications to data, machine learning and the "
        "infrastructure that runs it all — we design, build and deploy the software "
        "your business needs."
    ),
    "servicesTitle": "What we build",
    "servicesSubtitle": (
        "Six practices, one team. Most projects use more than one of them — we "
        "scope the work around the outcome, not the job title."
    ),
    "hostingEyebrow": "Hosting",
    "hostingTitle": "Docker-Based Application Hosting",
    "hostingTagline": "Deploy Anything. Run Anywhere.",
    "hostingBody": (
        "We provide modern Docker-based hosting for web applications, APIs, backend "
        "services, and custom software. Every application runs in its own isolated "
        "container environment, giving you greater flexibility, security, and control. "
        "Whether your application is built with Django, Node.js, Laravel, Python, Go, "
        "or another technology, we can containerise and deploy it."
    ),
    "hostingFeaturesTitle": "Hosting features",
    "hostingFeatureIcon": "check_circle",
    "hostingClosingLine": "Bring your application. We'll handle the infrastructure.",
    # heroImage / servicesImage / hostingImage are intentionally omitted: they're
    # Wagtail Image FKs, not plain values, so there's no file to seed from a
    # migration. Upload them once via the page's image choosers in Wagtail admin —
    # until then the page simply renders without artwork.
}


DEFAULT_SERVICE_CARDS = [
    _block(
        "service",
        {
            "icon": "language",
            "title": "Web Development",
            "description": (
                "We design and build modern, scalable, and high-performance web "
                "applications. From business websites and dashboards to complex SaaS "
                "platforms, we create solutions tailored to your needs."
            ),
            "bulletsTitle": "What we build",
            "bullets": [
                "Business websites",
                "Web applications",
                "SaaS platforms",
                "E-commerce platforms",
                "Custom dashboards",
                "APIs and backend systems",
            ],
        },
    ),
    _block(
        "service",
        {
            "icon": "smartphone",
            "title": "Mobile App Development",
            "description": (
                "We develop powerful mobile applications that deliver seamless "
                "experiences across devices. From idea to deployment, we build scalable "
                "apps designed for real users."
            ),
            "bulletsTitle": "What we build",
            "bullets": [
                "Android applications",
                "iOS applications",
                "Cross-platform apps",
                "Business applications",
                "Customer-facing platforms",
                "API integrations",
            ],
        },
    ),
    _block(
        "service",
        {
            "icon": "desktop_windows",
            "title": "Desktop Application Development",
            "description": (
                "We build reliable desktop software for businesses and organisations "
                "that need powerful applications beyond the browser."
            ),
            "bulletsTitle": "What we build",
            "bullets": [
                "Windows applications",
                "macOS applications",
                "Linux applications",
                "Internal business software",
                "Data management systems",
                "Custom enterprise tools",
            ],
        },
    ),
    _block(
        "service",
        {
            "icon": "insights",
            "title": "Data Analytics",
            "description": (
                "Turn raw data into meaningful insights. We help businesses collect, "
                "process, analyse, and visualise data to support better decision-making."
            ),
            "bulletsTitle": "Services include",
            "bullets": [
                "Data analysis",
                "Data cleaning and transformation",
                "Business intelligence",
                "Data visualisation",
                "Custom dashboards",
                "Automated reporting",
            ],
        },
    ),
    _block(
        "service",
        {
            "icon": "smart_toy",
            "title": "Machine Learning & AI",
            "description": (
                "We develop intelligent systems that help businesses automate processes, "
                "make predictions, and discover patterns in their data."
            ),
            "bulletsTitle": "Services include",
            "bullets": [
                "Predictive analytics",
                "Classification and regression models",
                "Recommendation systems",
                "Natural language processing",
                "Computer vision",
                "Custom AI solutions",
                "Machine learning model deployment",
            ],
        },
    ),
    _block(
        "service",
        {
            "icon": "settings_suggest",
            "title": "DevOps & Cloud Infrastructure",
            "description": (
                "We help businesses build reliable, automated, and scalable software "
                "infrastructure. From development pipelines to production environments, "
                "we streamline how applications are built and deployed."
            ),
            "bulletsTitle": "Services include",
            "bullets": [
                "CI/CD pipelines",
                "Cloud infrastructure",
                "Infrastructure automation",
                "Docker and containerisation",
                "Monitoring and logging",
                "Deployment automation",
                "Server management",
            ],
        },
    ),
]


# Icons are left empty so the page-level hostingFeatureIcon applies uniformly.
DEFAULT_HOSTING_FEATURES = [
    _block("feature", {"icon": "", "text": text})
    for text in [
        "Docker container deployment",
        "Isolated application environments",
        "Custom domain support",
        "SSL certificates",
        "Reverse proxy configuration",
        "Environment variable management",
        "Database deployment",
        "Automated deployments",
        "Application monitoring",
        "Backup solutions",
        "Scalable infrastructure",
    ]
]


DEFAULT_HOSTING_CTA_BUTTONS = [
    _block(
        "button",
        {
            "label": "Talk to us about hosting",
            "icon": "chat",
            "action": "tawk",
            "href": "",
            "message": "Hi — I'd like to ask about Docker-based application hosting.",
            "kind": "primary",
            "audience": "all",
        },
    ),
]


AI_PILLARS = [
    (
        "menu_book",
        "AI that knows",
        "It answers using your business's own information, not guesswork.",
        [
            {
                "icon": "find_in_page",
                "title": "Answers from your documents",
                "term": "Retrieval-Augmented Generation (RAG)",
                "description": "Before replying, the AI looks up the relevant pages in your files, then answers from them and shows where the answer came from.",
                "example": "A staff member asks \"How many leave days do I get?\" and gets the answer with a link to the HR policy.",
            },
            {
                "icon": "data_object",
                "title": "Tidy, checked data",
                "term": "Structured outputs & schemas",
                "description": "The AI fills in a fixed form instead of writing free text, and every field is checked before your software saves it.",
                "example": "A supplier invoice arrives as a PDF and its date, amount and VAT land in the right columns.",
            },
        ],
    ),
    (
        "bolt",
        "AI that acts",
        "It does the work, not just the talking.",
        [
            {
                "icon": "smart_toy",
                "title": "AI assistants that complete tasks",
                "term": "AI agents",
                "description": "An agent breaks a request into steps, picks the right tool for each one and asks a person to approve anything sensitive.",
                "example": "\"Follow up on overdue invoices\": it finds them, drafts the reminders and waits for your OK to send.",
            },
            {
                "icon": "hub",
                "title": "Connected to your software",
                "term": "Integrations & Model Context Protocol (MCP)",
                "description": "MCP is a standard \"plug\" that lets AI safely use your apps and databases, with only the access you allow.",
                "example": "Your assistant checks stock in your inventory system and books a delivery in your calendar.",
            },
            {
                "icon": "account_tree",
                "title": "Multi-step processes",
                "term": "AI workflow orchestration",
                "description": "We map out who does what, in which order, and what happens when something fails, so long jobs finish properly.",
                "example": "A new application is read, checked, routed to the right person and followed up automatically.",
            },
        ],
    ),
    (
        "verified_user",
        "AI you can trust",
        "Tested, watched and kept within limits.",
        [
            {
                "icon": "rule",
                "title": "Testing and safety checks",
                "term": "Evaluation, guardrails & observability",
                "description": "We test answers for accuracy, block misuse, limit what the AI may do and keep a record of every step, including cost.",
                "example": "If an answer is not backed by your documents, the AI says it does not know instead of making one up.",
            },
        ],
    ),
]

AI_STEPS = [
    ("search", "Discover", "We learn how your work is done today and where time is lost."),
    ("architecture", "Design", "We plan what the AI will do, what data it needs and where people stay in charge."),
    ("construction", "Build", "We create the assistant and connect it to your documents and systems."),
    ("fact_check", "Test", "We check accuracy, security and behaviour with real examples."),
    ("rocket_launch", "Launch", "We put it into the tools your team already uses."),
    ("trending_up", "Improve", "We monitor how it performs and keep making it better."),
]

DEFAULT_AI_SECTION = {
    "aiEyebrow": "AI Engineering as a Service",
    "aiTitle": "AI Engineering & Agentic Systems Development",
    "aiTagline": "Beyond chatbots: AI that knows your business, gets work done and can be trusted.",
    "aiBody": (
        "A chatbot talks. An AI system can also look things up in your documents, use "
        "your software and carry out tasks step by step. \"Agentic\" simply means the "
        "AI can work towards a goal, choosing what to do next, while you stay in control. "
        "We design, build and connect these systems around the way you work."
    ),
    "aiStepsTitle": "How an AI project works",
    "aiStepsSubtitle": "No big leap of faith: we start small, prove it works and grow from there.",
    "aiToolsTitle": "Tools we build with",
    "aiClosingTitle": "Build more than a chatbot",
    "aiClosingLine": "Tell us the task that eats your team's time, and we'll show you what AI can do with it.",
}


DEFAULT_AI_PILLARS = [
    _block("pillar", {"icon": icon, "title": title, "summary": summary, "services": services})
    for icon, title, summary, services in AI_PILLARS
]


DEFAULT_AI_STEPS = [
    _block("step", {"icon": icon, "title": title, "text": text})
    for icon, title, text in AI_STEPS
]


DEFAULT_AI_TOOLS = [
    _block("tool", name)
    for name in [
        "Python",
        "LangGraph",
        "LangChain",
        "Model Context Protocol",
        "PostgreSQL + pgvector",
        "Pydantic",
        "LangSmith",
    ]
]


DEFAULT_AI_CTA_BUTTONS = [
    _block(
        "button",
        {
            "label": "Discuss your AI project",
            "icon": "chat",
            "action": "tawk",
            "href": "",
            "message": "Hi — I'd like to discuss an AI project.",
            "kind": "primary",
            "audience": "all",
        },
    ),
]
