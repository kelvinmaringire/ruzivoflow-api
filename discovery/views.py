"""SEO and LLM discovery files served at the site root.

Built with the standard library and plain Django only, in the same style as
documentation/views.py (which owns /documentation/llms.txt and
/documentation/sitemap.xml; these files link to those rather than copy them).
"""
import html
import re
from xml.sax.saxutils import escape

from django.conf import settings
from django.db.models import Max
from django.http import HttpResponse
from django.utils.html import strip_tags
from django.views.decorators.cache import cache_control
from django.views.decorators.http import require_safe

from blog.models import Category, Post, Tag
from blog.page_views import HIDDEN_CATEGORY_SLUG
from pricing.models import Plan

SITE_NAME = "Ruzivoflow"
PRODUCT_SUMMARY = (
    "Ruzivoflow is a visual, no-code workflow builder that automates recurring reports: "
    "read files and databases, clean and combine data, chart it, run machine learning and "
    "text analysis, then produce PDF/Word reports and email them on a schedule."
)

# Public marketing pages: (path, title, description). The paths match the
# routes in ruzivoflow/urls.py and the links the templates use.
PAGES = [
    ("/", "Home", "What Ruzivoflow is and what it automates"),
    ("/services", "Services", "Services offered alongside the product"),
    ("/pricing", "Pricing", "Plans, prices and what each plan includes"),
    ("/blog", "Blog", "Articles, tutorials and product news"),
    ("/documentation/", "Documentation", "Guides, tutorials and a reference page for every node"),
    ("/terms-of-service", "Terms of Service", "Terms for using Ruzivoflow"),
    ("/privacy-policy", "Privacy Policy", "How Ruzivoflow handles personal data"),
]

# Never meant for crawlers: CMS/admin, the JSON API, auth flows and the signed-in app.
ROBOTS_DISALLOW = [
    "/admin/",
    "/django-admin/",
    "/api/",
    "/accounts/",
    "/auth/",
    "/dashboard",
    "/app/",
]

LLMS_RECENT_POSTS = 10
CACHE = cache_control(public=True, max_age=3600)


def base_url(request) -> str:
    """PUBLIC_SITE_URL when set, else this request's own origin."""
    return getattr(settings, "PUBLIC_SITE_URL", "") or request.build_absolute_uri("/").rstrip("/")


def _text(body: str) -> HttpResponse:
    return HttpResponse(body, content_type="text/plain; charset=utf-8")


def _xml(body: str) -> HttpResponse:
    return HttpResponse('<?xml version="1.0" encoding="UTF-8"?>\n' + body, content_type="application/xml; charset=utf-8")


def _w3c(dt) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+00:00") if dt else ""


def _plain(rich_text: str) -> str:
    # Newline before block tags so paragraphs and list items keep their breaks.
    text = re.sub(r"<(/?(p|h[1-6]|li|ul|ol|blockquote|pre|br)\b)", r"\n<\1", rich_text or "")
    text = html.unescape(strip_tags(text))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _published_posts():
    return Post.objects.filter(status="published").order_by("-published_at", "-created_at")


def _post_description(post) -> str:
    if post.meta_description:
        return " ".join(post.meta_description.split())
    words = _plain(post.content).split()
    return " ".join(words[:30]) + ("..." if len(words) > 30 else "")


def _price(cents: int, currency: str) -> str:
    return "Free" if not cents else f"{currency} {cents / 100:,.2f}"


# ---------------------------------------------------------------- robots.txt

@require_safe
@CACHE
def robots_txt(request):
    base = base_url(request)
    lines = [
        "# Ruzivoflow robots.txt",
        "# Search engines and AI crawlers are welcome on all public pages.",
        f"# AI-readable overview: {base}/llms.txt",
        "",
        "User-agent: *",
        "Allow: /",
    ]
    lines += [f"Disallow: {path}" for path in ROBOTS_DISALLOW]
    lines += ["", f"Sitemap: {base}/sitemap.xml"]
    return _text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ sitemaps

@require_safe
@CACHE
def sitemap_index(request):
    base = base_url(request)
    blog_lastmod = _published_posts().aggregate(m=Max("updated_at"))["m"]
    entries = [
        (f"{base}/sitemap-pages.xml", None),
        (f"{base}/sitemap-blog.xml", blog_lastmod),
        (f"{base}/documentation/sitemap.xml", None),
    ]
    body = ['<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for loc, lastmod in entries:
        item = f"  <sitemap><loc>{escape(loc)}</loc>"
        if lastmod:
            item += f"<lastmod>{_w3c(lastmod)}</lastmod>"
        body.append(item + "</sitemap>")
    body.append("</sitemapindex>\n")
    return _xml("\n".join(body))


def _urlset(entries) -> HttpResponse:
    body = ['<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for loc, lastmod in entries:
        item = f"  <url><loc>{escape(loc)}</loc>"
        if lastmod:
            item += f"<lastmod>{_w3c(lastmod)}</lastmod>"
        body.append(item + "</url>")
    body.append("</urlset>\n")
    return _xml("\n".join(body))


@require_safe
@CACHE
def sitemap_pages(request):
    base = base_url(request)
    return _urlset((f"{base}{path}", None) for path, _, _ in PAGES)


@require_safe
@CACHE
def sitemap_blog(request):
    base = base_url(request)
    posts = _published_posts()
    entries = [(f"{base}/blog/post/{post.slug}", post.updated_at) for post in posts]
    # Listing pages only where they would show something: an empty category
    # or tag page is thin content search engines would rather not see.
    categories = (
        Category.objects.filter(posts__status="published")
        .exclude(slug=HIDDEN_CATEGORY_SLUG)
        .annotate(lastmod=Max("posts__updated_at"))
        .order_by("slug")
    )
    entries += [(f"{base}/blog/category/{c.slug}", c.lastmod) for c in categories]
    tags = (
        Tag.objects.filter(posts__status="published")
        .annotate(lastmod=Max("posts__updated_at"))
        .order_by("slug")
    )
    entries += [(f"{base}/blog/tag/{t.slug}", t.lastmod) for t in tags]
    return _urlset(entries)


# --------------------------------------------------------------- llms.txt

def _plan_lines():
    lines = []
    for plan in Plan.objects.all():
        details = [
            f"{_price(plan.price_monthly_cents, plan.currency)} per month",
            f"{_price(plan.price_yearly_cents, plan.currency)} per year",
            "unlimited workflows" if plan.max_workflows is None else f"up to {plan.max_workflows} workflows",
            "AI assistant included" if plan.ai_assistant_enabled else "no AI assistant",
        ]
        lines.append(f"- {plan.name}: " + "; ".join(details))
    return lines


@require_safe
@CACHE
def llms_txt(request):
    """llmstxt.org index for the whole site; the docs keep their own, linked below."""
    base = base_url(request)
    lines = [f"# {SITE_NAME}", "", f"> {PRODUCT_SUMMARY}", ""]
    lines += ["## Product", ""]
    lines += [f"- [{title}]({base}{path}): {desc}" for path, title, desc in PAGES[:3]]
    lines += [
        "",
        "## Documentation",
        "",
        f"- [Documentation index]({base}/documentation/llms.txt): every documentation page, as Markdown",
        f"- [Full documentation]({base}/documentation/llms-full.txt): all documentation in one Markdown file",
        f"- [Documentation JSON]({base}/documentation/index.json): pages with metadata, for RAG loaders",
        "",
    ]
    posts = list(_published_posts()[:LLMS_RECENT_POSTS])
    if posts:
        lines += ["## Blog", ""]
        lines += [f"- [{p.title}]({base}/blog/post/{p.slug}): {_post_description(p)}" for p in posts]
        lines.append("")
    lines += ["## Optional", ""]
    lines += [f"- [{title}]({base}{path}): {desc}" for path, title, desc in PAGES[3:] if path != "/documentation/"]
    lines += [
        f"- [Full site overview]({base}/llms-full.txt): product, pricing and every blog post in one file",
        f"- [Sitemap]({base}/sitemap.xml)",
    ]
    return _text("\n".join(lines) + "\n")


@require_safe
@CACHE
def llms_full_txt(request):
    base = base_url(request)
    parts = [f"# {SITE_NAME}\n\n> {PRODUCT_SUMMARY}\n\nSource: {base}/"]

    pages = "\n".join(f"- {title}: {base}{path} - {desc}" for path, title, desc in PAGES)
    parts.append(f"## Pages\n\n{pages}")

    plans = _plan_lines()
    if plans:
        parts.append(
            f"## Pricing\n\nSource: {base}/pricing\n\n" + "\n".join(plans)
            + "\n\nSee the pricing page for Enterprise and current offers."
        )

    parts.append(
        "## Documentation\n\n"
        f"The full product documentation is a separate file: {base}/documentation/llms-full.txt\n"
        f"Index of documentation pages: {base}/documentation/llms.txt"
    )

    for post in _published_posts().select_related("category"):
        meta = [f"Source: {base}/blog/post/{post.slug}"]
        if post.published_at:
            meta.append(f"Published: {post.published_at.date().isoformat()}")
        if post.category:
            meta.append(f"Category: {post.category.name}")
        parts.append(f"## Blog: {post.title}\n\n" + "\n".join(meta) + "\n\n" + _plain(post.content))

    return _text("\n\n---\n\n".join(parts) + "\n")


# ----------------------------------------------------- humans.txt, security.txt

HUMANS_TXT = """\
/* TEAM */
Product: Ruzivoflow
Site: {base}

/* SITE */
Language: English
Standards: HTML5, CSS3, RFC 9116 (security.txt), llmstxt.org
Backend: Python, Django, Wagtail CMS, Django REST Framework, Django Channels, Celery
Frontend: Vue 3, Quasar, Tailwind CSS
Data: PostgreSQL, Redis
"""


@require_safe
@CACHE
def humans_txt(request):
    return _text(HUMANS_TXT.format(base=base_url(request)))


@require_safe
@CACHE
def security_txt(request):
    base = base_url(request)
    lines = [
        f"Contact: {settings.SECURITY_TXT_CONTACT}",
        f"Expires: {settings.SECURITY_TXT_EXPIRES}",
        "Preferred-Languages: en",
        f"Canonical: {base}/.well-known/security.txt",
    ]
    return _text("\n".join(lines) + "\n")
