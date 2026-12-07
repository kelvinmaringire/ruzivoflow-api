"""Public documentation: HTML for people, Markdown/JSON/llms.txt for RAG loaders."""
from xml.sax.saxutils import escape

from django.db import DatabaseError
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_safe

from .repository import NODE_SECTION, OVERVIEW_SLUG, absolutize, get_repository, plain_text

SITE_NAME = "Ruzivoflow Documentation"
SITE_SUMMARY = (
    "Ruzivoflow is a visual, no-code workflow builder that automates recurring reports: "
    "read files and databases, clean and combine data, chart it, run machine learning and "
    "text analysis, then produce PDF/Word reports and email them on a schedule. "
    "This documentation covers getting started, the user guide, the AI assistant, tutorials "
    "and a reference page for every node."
)


def _base_url(request) -> str:
    return request.build_absolute_uri("/").rstrip("/")


def _render_page(request, page, template="documentation/page.html", extra=None):
    repo = get_repository()
    prev_page, next_page = repo.adjacent(page)
    context = {
        "repo": repo,
        "page": page,
        "prev_page": prev_page,
        "next_page": next_page,
        "canonical_url": request.build_absolute_uri(page.url),
        "markdown_url": request.build_absolute_uri(page.md_url),
        **(extra or {}),
    }
    return render(request, template, context)


@require_safe
def home(request):
    repo = get_repository()
    return _render_page(request, repo.sequence[0])


@require_safe
def section_index(request, section):
    if section == NODE_SECTION:
        return node_index(request)
    page = get_repository().first_in_section(section)
    if page is None:
        raise Http404("Unknown documentation section")
    return redirect(page.url)


class NodeIcons:
    """The icon the editor's node library shows for a node page (Node.icon).
    Nodes not in the Node table fall back to their category's Material icon,
    then to a generic one."""

    def __init__(self):
        from node_editor.models import Node, NodeCategory

        self.urls, self.category_icons = {}, {}
        try:
            for node in Node.objects.select_related("icon"):
                url = node.icon.file.url if node.icon_id and node.icon else None
                if url:
                    self.urls.setdefault(node.name.lower(), url)
                    self.urls.setdefault(node.html_id.lower(), url)
            self.category_icons = {c.name: c.icon for c in NodeCategory.objects.all()}
        except DatabaseError:
            pass  # docs still render, with fallback icons only

    def for_page(self, page) -> dict:
        keys = [page.title.lower(), page.slug.replace("-", "_"), *(a.lower() for a in page.meta.get("aliases", []))]
        return {
            "icon_url": next((self.urls[k] for k in keys if k in self.urls), None),
            "fallback_icon": self.category_icons.get(page.category) or "widgets",
        }


def node_groups_with_icons(repo):
    """Node pages grouped by category, each with its icon."""
    icons = NodeIcons()
    return [
        {**group, "items": [{"page": p, **icons.for_page(p)} for p in group["pages"]]}
        for group in repo.node_categories
    ]


@require_safe
def node_index(request):
    repo = get_repository()
    page = repo.get(NODE_SECTION, OVERVIEW_SLUG)
    if page is None:
        raise Http404("Node reference overview missing")
    return _render_page(request, page, "documentation/node_index.html", {"node_groups": node_groups_with_icons(repo)})


@require_safe
def page(request, section, slug):
    if section == NODE_SECTION and slug == OVERVIEW_SLUG:
        return redirect("documentation:node_index")
    doc = get_repository().get(section, slug)
    if doc is None:
        raise Http404("Documentation page not found")
    extra = {"node_icon": NodeIcons().for_page(doc)} if doc.is_node else None
    return _render_page(request, doc, extra=extra)


@require_safe
def page_markdown(request, section, slug):
    doc = get_repository().get(section, slug)
    if doc is None:
        raise Http404("Documentation page not found")
    body = absolutize(doc.source, _base_url(request))
    response = HttpResponse(body, content_type="text/markdown; charset=utf-8")
    response["X-Robots-Tag"] = "noindex"
    return response


@require_safe
def llms_txt(request):
    """llmstxt.org index: one line per page, pointing at its Markdown."""
    repo = get_repository()
    base = _base_url(request)
    lines = [f"# {SITE_NAME}", "", f"> {SITE_SUMMARY}", ""]
    lines += [
        "Every page is available as Markdown with YAML front matter (append `.md` to the page path). "
        "Each file has one `#` title and `##` sections, so it splits cleanly by header.",
        "",
    ]
    for section in repo.sections:
        if section["id"] == NODE_SECTION:
            continue
        lines += [f"## {section['title']}", ""]
        lines += [f"- [{p.title}]({base}{p.md_url}): {p.description}" for p in section["pages"]]
        lines.append("")
    overview = repo.get(NODE_SECTION, OVERVIEW_SLUG)
    for group in repo.node_categories:
        lines += [f"## Node Reference: {group['title']}", ""]
        lines += [f"- [{p.title}]({base}{p.md_url}): {p.description}" for p in group["pages"]]
        lines.append("")
    lines += ["## Optional", ""]
    if overview:
        lines.append(f"- [Node Reference overview]({base}{overview.md_url}): every node grouped by category")
    lines += [
        f"- [Full documentation]({base}/documentation/llms-full.txt): every page in one Markdown file",
        f"- [JSON index]({base}/documentation/index.json): pages with metadata and content",
        f"- [Sitemap]({base}/documentation/sitemap.xml)",
    ]
    return HttpResponse("\n".join(lines) + "\n", content_type="text/plain; charset=utf-8")


@require_safe
def llms_full_txt(request):
    """Every page, front matter included, separated so loaders can split per page."""
    repo = get_repository()
    base = _base_url(request)
    parts = [f"# {SITE_NAME}\n\n> {SITE_SUMMARY}\n"]
    for doc in repo.all_pages():
        overview = doc.section == NODE_SECTION and doc.slug == OVERVIEW_SLUG
        parts.append(f"<!-- Source: {base}{doc.url}{' (overview)' if overview else ''} -->\n" + absolutize(doc.source, base).strip())
    body = "\n\n---\n\n".join(parts) + "\n"
    return HttpResponse(body, content_type="text/plain; charset=utf-8")


def _page_record(doc, base):
    meta = doc.meta
    return {
        "id": doc.key,
        "title": doc.title,
        "description": doc.description,
        "section": doc.section,
        "section_title": meta.get("section_title", ""),
        "doc_type": doc.doc_type,
        "category": doc.category or None,
        "node_type": meta.get("node_type"),
        "aliases": meta.get("aliases", []),
        "url": f"{base}{doc.url}",
        "markdown_url": f"{base}{doc.md_url}",
        "headings": doc.headings,
        "images": [f"{base}{src}" for src in meta.get("images", [])],
        "last_updated": str(meta.get("last_updated", "")),
        "content": absolutize(doc.body, base).strip(),
        "text": plain_text(doc.body),
    }


@require_safe
def index_json(request):
    repo = get_repository()
    base = _base_url(request)
    payload = {
        "name": SITE_NAME,
        "description": SITE_SUMMARY,
        "base_url": f"{base}/documentation/",
        "count": len(repo.sequence),
        "pages": [_page_record(doc, base) for doc in repo.all_pages()],
    }
    return JsonResponse(payload, json_dumps_params={"ensure_ascii": False, "indent": 1})


@require_safe
def sitemap_xml(request):
    repo = get_repository()
    base = _base_url(request)
    urls = []
    for doc in repo.all_pages():
        lastmod = doc.meta.get("last_updated")
        entry = f"  <url><loc>{escape(base + doc.url)}</loc>"
        if lastmod:
            entry += f"<lastmod>{escape(str(lastmod))}</lastmod>"
        urls.append(entry + "</url>")
    body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "\n".join(urls) + "\n</urlset>\n"
    )
    return HttpResponse(body, content_type="application/xml; charset=utf-8")

