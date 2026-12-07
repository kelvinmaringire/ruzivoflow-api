"""Load the Markdown documentation in ``content/`` and render it.

The Markdown files are the single source of truth. Each one has YAML front
matter (title, description, section, slug, ...) and exactly one ``# H1`` with
``## H2`` sections, so the same file serves three readers:

* people, as HTML at ``/documentation/<section>/<slug>/``;
* RAG loaders (LangChain ``MarkdownHeaderTextSplitter``, ``SitemapLoader``,
  ``WebBaseLoader`` ...), as raw Markdown at ``.../<slug>.md``, plus
  ``llms.txt``, ``llms-full.txt``, ``index.json`` and ``sitemap.xml``;
* the in-page search, through ``index.json``.

Guide pages are ordered by ``content/_nav.yaml``. Node pages are listed
automatically from ``content/node-reference/*.md`` and grouped by their
``category`` front-matter field.
"""
from __future__ import annotations

import html as html_lib
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import markdown
import yaml

CONTENT_DIR = Path(__file__).resolve().parent / "content"
NODE_SECTION = "node-reference"
OVERVIEW_SLUG = "overview"
BASE_PATH = "/documentation/"

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_CALLOUT = re.compile(r"<blockquote>\s*<p><strong>(Note|Tip|Warning):</strong>")
_CALLOUT_CLASS = {"Note": "info", "Tip": "tip", "Warning": "warning"}
_LEADING_H1 = re.compile(r"\A\s*<h1[^>]*>.*?</h1>\s*", re.S)
_SITE_PATH = re.compile(r'(?<=[("])/(documentation|static)/')
_MD_INLINE = [
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"`([^`]+)`"), r"\1"),
]


def absolutize(text: str, base_url: str) -> str:
    """Turn site paths (``/documentation/..``, ``/static/..``) inside Markdown links,
    images and quoted front-matter values into absolute URLs, so a chunk that a
    RAG system retrieves on its own still carries working links."""
    base = base_url.rstrip("/")
    return _SITE_PATH.sub(lambda m: f"{base}/{m.group(1)}/", text)


def plain_text(md_text: str) -> str:
    """Markdown body -> readable plain text (for search and JSON consumers)."""
    text = md_text
    for pattern, repl in _MD_INLINE:
        text = pattern.sub(repl, text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^>\s?", "", text, flags=re.M)
    text = re.sub(r"^\|?\s*-{3,}.*$", "", text, flags=re.M)
    text = re.sub(r"```\w*", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


@dataclass
class DocPage:
    section: str
    slug: str
    meta: dict
    body: str  # Markdown without front matter
    source: str  # whole file, front matter included
    html: str = ""
    body_html: str = ""  # html without the leading <h1>, for templates that draw their own title
    nav_title: str = ""
    toc: list = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.section}/{self.slug}"

    @property
    def title(self) -> str:
        return self.meta.get("title", self.slug)

    @property
    def description(self) -> str:
        return self.meta.get("description", "")

    @property
    def doc_type(self) -> str:
        return self.meta.get("doc_type", "guide")

    @property
    def category(self) -> str:
        return self.meta.get("category", "")

    @property
    def is_node(self) -> bool:
        return self.doc_type == "node"

    @property
    def url(self) -> str:
        if self.section == NODE_SECTION and self.slug == OVERVIEW_SLUG:
            return f"{BASE_PATH}{NODE_SECTION}/"
        return f"{BASE_PATH}{self.section}/{self.slug}/"

    @property
    def md_url(self) -> str:
        return f"{BASE_PATH}{self.section}/{self.slug}.md"

    @property
    def headings(self) -> list[str]:
        return [item["title"] for item in self.toc]


def _parse(path: Path, section: str) -> DocPage:
    source = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(source)
    meta = yaml.safe_load(match.group(1)) if match else {}
    body = source[match.end():] if match else source
    page = DocPage(section=section, slug=meta.get("slug") or path.stem, meta=meta or {}, body=body, source=source)

    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "attr_list", "sane_lists"],
        extension_configs={"toc": {"toc_depth": "2-2"}},
    )
    html = md.convert(body)
    html = _CALLOUT.sub(
        lambda m: f'<blockquote class="doc-callout doc-callout--{_CALLOUT_CLASS[m.group(1)]}">'
                  f"<p><strong>{m.group(1)}:</strong>",
        html,
    )
    html = html.replace("<img ", '<img loading="lazy" class="doc-shot" ')
    html = html.replace("<table>", '<div class="doc-table-wrap"><table>').replace("</table>", "</table></div>")
    page.html = html
    page.body_html = _LEADING_H1.sub("", html, count=1)
    # toc_depth "2-2" keeps only the ## sections: the right-hand "On this page" list.
    page.toc = [{"id": t["id"], "title": html_lib.unescape(t["name"])} for t in md.toc_tokens]
    return page


class DocRepository:
    def __init__(self, content_dir: Path = CONTENT_DIR):
        nav = yaml.safe_load((content_dir / "_nav.yaml").read_text(encoding="utf-8"))
        self.pages: dict[str, DocPage] = {}
        self.sections: list[dict] = []

        for section in nav["sections"]:
            entry = {"id": section["id"], "title": section["title"], "pages": []}
            for nav_page in section.get("pages", []):
                path = content_dir / section["id"] / f"{nav_page['id']}.md"
                if not path.exists():
                    continue
                page = _parse(path, section["id"])
                page.meta.setdefault("section_title", section["title"])
                page.nav_title = nav_page.get("title", page.title)
                self.pages[page.key] = page
                entry["pages"].append(page)
            self.sections.append(entry)

        nodes = []
        for path in sorted((content_dir / NODE_SECTION).glob("*.md")):
            if path.stem == OVERVIEW_SLUG:
                continue
            page = _parse(path, NODE_SECTION)
            page.nav_title = page.title
            self.pages[page.key] = page
            nodes.append(page)
        nodes.sort(key=lambda p: (p.meta.get("category_order", 999), p.meta.get("order", 999), p.title.lower()))
        self.nodes = nodes

        self.node_categories: list[dict] = []
        for node in nodes:
            if not self.node_categories or self.node_categories[-1]["title"] != node.category:
                self.node_categories.append({"title": node.category, "slug": re.sub(r"[^a-z0-9]+", "-", node.category.lower()), "pages": []})
            self.node_categories[-1]["pages"].append(node)

        guide_sequence = [p for s in self.sections for p in s["pages"]]
        self.sequence = guide_sequence + nodes
        self._position = {p.key: i for i, p in enumerate(self.sequence)}

    def get(self, section: str, slug: str) -> DocPage | None:
        return self.pages.get(f"{section}/{slug}")

    def first_in_section(self, section: str) -> DocPage | None:
        for entry in self.sections:
            if entry["id"] == section and entry["pages"]:
                return entry["pages"][0]
        return None

    def adjacent(self, page: DocPage) -> tuple[DocPage | None, DocPage | None]:
        i = self._position.get(page.key)
        if i is None:
            return None, None
        prev_page = self.sequence[i - 1] if i > 0 else None
        next_page = self.sequence[i + 1] if i + 1 < len(self.sequence) else None
        return prev_page, next_page

    def all_pages(self) -> list[DocPage]:
        return list(self.sequence)


_lock = threading.Lock()
_cache: dict = {"signature": None, "repo": None}


def _signature(content_dir: Path) -> tuple:
    return tuple(sorted((str(p), p.stat().st_mtime_ns) for p in content_dir.rglob("*") if p.is_file()))


def get_repository() -> DocRepository:
    """Shared repository, rebuilt only when a content file is added, removed or
    edited, so Markdown edits show up without restarting the server."""
    signature = _signature(CONTENT_DIR)
    with _lock:
        if _cache["signature"] != signature:
            _cache["repo"] = DocRepository(CONTENT_DIR)
            _cache["signature"] = signature
        return _cache["repo"]
