"""Default CMS content for the Services page, seeded by migration 0002.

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
