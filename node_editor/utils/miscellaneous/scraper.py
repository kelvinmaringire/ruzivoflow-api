"""
Ruzivoflow Scraper Node — Playwright session manager, selector engine, and pipeline execution.

Interactive sessions expose an accessibility-tree-driven element registry (selector-first execution).
The frontend interacts via ``target_id``; the backend resolves stable selectors and runs Playwright actions.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import pandas as pd
from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)
from playwright.sync_api import sync_playwright
from node_editor.models import NodeItem
from node_editor.utils.data.api import _persist_parquet
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

logger = logging.getLogger(__name__)

SCRAPER_DEBUG = os.getenv("SCRAPER_DEBUG", "0") == "1"


def scraper_debug(
    step: str,
    session_id: str | None = None,
    *,
    level: int = logging.INFO,
    **extra: Any,
) -> None:
    """Log a milestone."""
    if level == logging.DEBUG and not SCRAPER_DEBUG:
        return
    sid = session_id or "-"
    parts = [f"[SCRAPER] session={sid}", step]
    if extra:
        parts.append(
            " ".join(f"{key}={value}" for key, value in extra.items())
        )
    logger.log(level, " | ".join(parts))


VIEWPORT = {"width": 1280, "height": 720}
NAVIGATION_TIMEOUT_MS = 30_000
IDLE_TIMEOUT_SEC = 600
BLOCKED_RESOURCE_TYPES = frozenset({"image", "media", "font"})
MAX_REGISTRY_ELEMENTS = 500

# Click/type targets (buttons, links, inputs, …)
INTERACTIVE_ROLES = frozenset({
    "link",
    "button",
    "textbox",
    "checkbox",
    "radio",
    "combobox",
    "searchbox",
    "menuitem",
    "menuitemcheckbox",
    "menuitemradio",
    "tab",
    "switch",
    "slider",
    "option",
    "spinbutton",
})

# Scrape-only text targets (headings, lists, content blocks — not clickable)
EXTRACTABLE_CONTENT_ROLES = frozenset({
    "heading",
    "paragraph",
    "statictext",
    "list",
    "listitem",
    "contentblock",
})

# All roles emitted in element_registry
REGISTRY_ROLES = INTERACTIVE_ROLES | EXTRACTABLE_CONTENT_ROLES

ROLE_TO_TAG: dict[str, str] = {
    "link": "a",
    "button": "button",
    "textbox": "input",
    "checkbox": "input",
    "radio": "input",
    "combobox": "select",
    "searchbox": "input",
    "tab": "button",
    "switch": "input",
    "slider": "input",
    "option": "option",
    "spinbutton": "input",
    "heading": "h1",
    "paragraph": "p",
    "statictext": "span",
    "list": "ul",
    "listitem": "li",
    "contentblock": "motion.div",
}

# WebSocket outbound message types (must match frontend useScraperProtocol / Scraper.vue)
WS_MSG_READY = "ready"
WS_MSG_SELECTOR = "selector"
WS_MSG_PICKER_RESULT = "picker_result"  # legacy alias; prefer WS_MSG_SELECTOR
WS_MSG_PICKER_STATE = "picker_state"
WS_MSG_ELEMENT_REGISTRY = "element_registry"
WS_MSG_ELEMENT_RESOLVED = "element_resolved"
WS_MSG_ACTION_RESULT = "action_result"
WS_MSG_SELECTOR_TEST = "selector_test"
WS_MSG_STATUS = "status"
WS_MSG_URL_CHANGED = "url_changed"
WS_MSG_PAGE_CONTEXT = "page_context"
WS_MSG_ERROR = "error"


def normalize_session_id(session_id: str | int | None) -> str:
    """WebSocket session ids are always strings (matches frontend session_id)."""
    if session_id is None:
        return str(uuid.uuid4())
    return str(session_id).strip()


def make_ready_message(session_id: str | int) -> dict[str, Any]:
    return {"type": WS_MSG_READY, "session_id": normalize_session_id(session_id)}


def make_picker_state_message(enabled: bool) -> dict[str, Any]:
    """Authoritative picker toggle state for the frontend."""
    return {"type": WS_MSG_PICKER_STATE, "enabled": bool(enabled)}


def make_selector_message(
    info: dict[str, Any] | None,
    selectors: dict[str, str] | None,
) -> dict[str, Any]:
    """Element pick payload for useScraperProtocol → onSelector handler."""
    info = info or {}
    selectors = selectors or {}
    tag = info.get("tag") or ""
    text = (info.get("text") or "").strip()
    playwright = selectors.get("playwright") or ""
    css = selectors.get("css") or ""
    xpath = selectors.get("xpath") or ""
    pick: dict[str, Any] = {
        **info,
        "tag": tag,
        "text": text,
        "playwright": playwright,
        "css": css,
        "xpath": xpath,
    }
    return {
        "type": WS_MSG_SELECTOR,
        "tag": tag,
        "text": text,
        "playwright": playwright,
        "css": css,
        "xpath": xpath,
        "pick": pick,
        "selectors": {
            "playwright": playwright,
            "css": css,
            "xpath": xpath,
        },
        "info": info,
    }


def make_picker_result_message(
    info: dict[str, Any] | None,
    selectors: dict[str, str] | None,
) -> dict[str, Any]:
    """Legacy picker_result envelope (same fields as selector)."""
    message = make_selector_message(info, selectors)
    message["type"] = WS_MSG_PICKER_RESULT
    return message


def make_status_message(message: str, phase: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"type": WS_MSG_STATUS, "message": message}
    if phase:
        payload["phase"] = phase
    return payload


def make_selector_test_message(
    success: bool,
    text: str = "",
    message: str = "",
) -> dict[str, Any]:
    return {
        "type": WS_MSG_SELECTOR_TEST,
        "success": bool(success),
        "text": text,
        "message": message,
    }


def normalize_inbound_message(content: dict[str, Any] | None) -> dict[str, Any]:
    """Unwrap frontend envelopes; accept flat {action, ...} messages."""
    if not isinstance(content, dict):
        return {}
    if content.get("action"):
        return content
    for key in ("payload", "data", "message"):
        nested = content.get(key)
        if isinstance(nested, dict) and nested.get("action"):
            return nested
    return content


def normalize_selector_payload(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Accept {selector: {...}} or a flat selector dict from the frontend."""
    if not raw:
        return {}
    nested = raw.get("selector")
    if isinstance(nested, dict):
        return nested
    return raw


def _literal_arg(expr: str) -> Any:
    """Parse a Python literal from generated locator strings (safe alternative to eval)."""
    return ast.literal_eval(expr.strip())


def make_page_context_message(
    url: str = "",
    title: str = "",
    viewport: dict[str, int] | None = None,
    *,
    scroll: dict[str, float] | None = None,
    ready_state: str = "",
    page_summary: dict[str, bool] | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Lightweight page state snapshot (no DOM tree)."""
    vp = viewport or VIEWPORT
    payload: dict[str, Any] = {
        "type": WS_MSG_PAGE_CONTEXT,
        "url": url,
        "title": title,
        "viewport": {"width": int(vp["width"]), "height": int(vp["height"])},
        "scroll": scroll or {"x": 0, "y": 0, "max_y": 0},
        "ready_state": ready_state or "unknown",
        "timestamp": int(timestamp if timestamp is not None else time.time()),
        "page_summary": page_summary
        or {
            "is_spa": False,
            "has_forms": False,
            "has_tables": False,
            "has_pagination": False,
        },
    }
    return payload


def make_element_registry_message(elements: list[dict[str, Any]]) -> dict[str, Any]:
    return {"type": WS_MSG_ELEMENT_REGISTRY, "elements": elements}


def make_element_resolved_message(element: dict[str, Any]) -> dict[str, Any]:
    return {"type": WS_MSG_ELEMENT_RESOLVED, "element": element}


def make_action_result_message(
    success: bool,
    *,
    action: str = "",
    target_id: str = "",
    text: str = "",
    message: str = "",
    url: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": WS_MSG_ACTION_RESULT,
        "success": bool(success),
        "action": action,
        "target_id": target_id,
        "text": text,
        "message": message,
    }
    if url:
        payload["url"] = url
    return payload


# ---------------------------------------------------------------------------
# Element registry (accessibility-tree interaction graph)
# ---------------------------------------------------------------------------


def infer_actions(role: str) -> list[str]:
    if role in EXTRACTABLE_CONTENT_ROLES:
        return ["extract"]
    if role in ("textbox", "searchbox", "combobox", "spinbutton"):
        return ["type", "extract", "click"]
    if role in ("checkbox", "radio", "switch"):
        return ["click", "extract"]
    return ["click", "extract"]


def _priority_score(role: str, name: str) -> float:
    score = 0.5
    if role in ("link", "button"):
        score += 0.3
    if role == "heading":
        score += 0.25
    if role == "paragraph":
        score += 0.15
    if role == "list":
        score += 0.2
    if role in ("listitem", "contentblock"):
        score += 0.12
    if name:
        score += min(len(name) / 80.0, 0.2)
    return round(min(score, 1.0), 2)


def _heading_level_from_tag(tag: str) -> int | None:
    tag = (tag or "").lower()
    if len(tag) == 2 and tag.startswith("h") and tag[1].isdigit():
        return int(tag[1])
    return None


def _entry_attrs(entry: dict[str, Any], attrs: dict[str, str]) -> dict[str, str]:
    """Merge DOM-read attrs with hints captured at registry build time."""
    merged = dict(attrs)
    for key in ("href", "id", "data-testid", "structural_css", "tag"):
        val = entry.get(key) or entry.get("dom_id" if key == "id" else key)
        if val:
            merged[key] = str(val)
    if entry.get("structural_css"):
        merged["structural_css"] = str(entry["structural_css"])
    return merged


def _playwright_candidate_chain(entry: dict[str, Any], attrs: dict[str, str]) -> list[str]:
    """
    Production-grade Playwright locators — semantic first, no hardcoded visible text.
    Priority: structural_css → testid/id → role+level/nth → structural locator
    """
    role = (entry.get("role") or "").lower()
    tag = (entry.get("tag") or ROLE_TO_TAG.get(role, "")).lower()
    ordinal = entry.get("ordinal")
    attrs = _entry_attrs(entry, attrs)
    candidates: list[str] = []

    structural = (attrs.get("structural_css") or "").strip()
    if structural:
        candidates.append(f"locator({structural!r})")

    test_id = attrs.get("data-testid") or attrs.get("data-test-id")
    if test_id:
        candidates.append(f"get_by_test_id({test_id!r})")

    el_id = attrs.get("id")
    if el_id:
        candidates.append(f"locator('#{el_id}')")

    if role == "heading":
        level = _heading_level_from_tag(tag)
        if level is not None:
            if ordinal is not None:
                candidates.append(f"get_by_role('heading', level={level}).nth({ordinal})")
            candidates.append(f"get_by_role('heading', level={level}).first")
        if tag:
            if ordinal is not None:
                candidates.append(f"locator('main {tag}').nth({ordinal})")
                candidates.append(f"locator('{tag}').nth({ordinal})")
            candidates.append(f"locator('main {tag}').first")
            candidates.append(f"locator('{tag}').first")

    elif role == "paragraph":
        if ordinal is not None:
            candidates.append(f"get_by_role('paragraph').nth({ordinal})")
            candidates.append(f"locator('main p').nth({ordinal})")
            candidates.append(f"locator('p').nth({ordinal})")
        candidates.append("get_by_role('paragraph').first")
        candidates.append("locator('main p').first")

    elif role == "list":
        list_tag = tag if tag in ("ul", "ol") else "ul"
        if ordinal is not None:
            candidates.append(f"get_by_role('list').nth({ordinal})")
            candidates.append(f"locator('main {list_tag}').nth({ordinal})")
            candidates.append(f"locator('{list_tag}').nth({ordinal})")
        candidates.append(f"locator('main {list_tag}').first")

    elif role == "listitem":
        if ordinal is not None:
            candidates.append(f"get_by_role('listitem').nth({ordinal})")
            candidates.append(f"locator('main li').nth({ordinal})")
            candidates.append(f"locator('li').nth({ordinal})")

    elif role == "contentblock":
        block_tag = tag if tag else "div"
        if ordinal is not None:
            candidates.append(f"locator('main {block_tag}').nth({ordinal})")
            candidates.append(f"locator('{block_tag}').nth({ordinal})")

    elif role == "link":
        href = (attrs.get("href") or "").strip()
        if href:
            if len(href) <= 200:
                candidates.append(f"locator({repr(f'a[href={href!r}]')})")
            else:
                candidates.append(f"locator({repr('a[href*=' + href[:48] + ']')})")
        if ordinal is not None:
            candidates.append(f"locator('main a[href]').nth({ordinal})")
            candidates.append(f"locator('a[href]').nth({ordinal})")

    elif role == "button":
        if ordinal is not None:
            candidates.append(f"locator('main button').nth({ordinal})")
            candidates.append(f"locator('button').nth({ordinal})")
        name = (entry.get("text") or "").strip()
        if name and len(name) <= 80:
            candidates.append(f"get_by_role('button', name={name!r})")
        candidates.append("get_by_role('button').first")

    elif role in ("textbox", "searchbox", "combobox"):
        name_attr = attrs.get("name")
        if name_attr:
            candidates.append(f"locator({(tag or 'input') + '[name=' + repr(name_attr) + ']'})")
        candidates.append(f"get_by_role({role!r}).first")

    elif role in INTERACTIVE_ROLES:
        candidates.append(f"get_by_role({role!r}).first")
        if tag:
            candidates.append(f"locator('{tag}').first")

    aria = attrs.get("aria-label")
    if aria and role not in EXTRACTABLE_CONTENT_ROLES:
        candidates.append(f"locator([aria-label={aria!r}])")

    return candidates


def _css_candidate_chain(entry: dict[str, Any], attrs: dict[str, str]) -> list[str]:
    """Structural CSS only — no Tailwind classes, no text= selectors."""
    role = (entry.get("role") or "").lower()
    tag = (entry.get("tag") or ROLE_TO_TAG.get(role, "")).lower()
    ordinal = entry.get("ordinal")
    attrs = _entry_attrs(entry, attrs)
    candidates: list[str] = []

    structural = (attrs.get("structural_css") or "").strip()
    if structural:
        candidates.append(structural)

    if attrs.get("data-testid"):
        candidates.append(f"[data-testid='{attrs['data-testid']}']")
    if attrs.get("id"):
        candidates.append(f"#{attrs['id']}")

    if role == "heading" and tag:
        if ordinal is not None:
            candidates.append(f"main {tag}:nth-of-type({ordinal + 1})")
            candidates.append(f"{tag}:nth-of-type({ordinal + 1})")
        candidates.append(f"main {tag}")
        candidates.append(tag)
    elif role == "paragraph":
        if ordinal is not None:
            candidates.append(f"main p:nth-of-type({ordinal + 1})")
            candidates.append(f"p:nth-of-type({ordinal + 1})")
        candidates.append("main p")
        candidates.append("p")
    elif role == "list":
        list_tag = tag if tag in ("ul", "ol") else "ul"
        if ordinal is not None:
            candidates.append(f"main {list_tag}:nth-of-type({ordinal + 1})")
            candidates.append(f"{list_tag}:nth-of-type({ordinal + 1})")
        candidates.append(f"main {list_tag}")
    elif role == "listitem":
        if ordinal is not None:
            candidates.append(f"main li:nth-of-type({ordinal + 1})")
            candidates.append(f"li:nth-of-type({ordinal + 1})")
    elif role == "contentblock" and tag:
        if ordinal is not None:
            candidates.append(f"main {tag}:nth-of-type({ordinal + 1})")
    elif role == "link":
        href = (attrs.get("href") or "").strip()
        if href:
            if len(href) <= 200:
                esc = href.replace("'", "\\'")
                candidates.append(f"a[href='{esc}']")
            else:
                candidates.append(f"a[href*='{href[:48]}']")
        candidates.append("main a[href]")
        candidates.append("a[href]")
    elif role == "button":
        if ordinal is not None:
            candidates.append(f"main button:nth-of-type({ordinal + 1})")
            candidates.append(f"button:nth-of-type({ordinal + 1})")
        candidates.append("main button")
        candidates.append("button")
    elif tag:
        candidates.append(f"main {tag}")
        candidates.append(tag)

    return candidates


def _structural_xpath_candidates(entry: dict[str, Any], attrs: dict[str, str]) -> list[str]:
    """Positional / attribute XPath — never matches on visible text content."""
    role = (entry.get("role") or "").lower()
    tag = (entry.get("tag") or ROLE_TO_TAG.get(role, "")).lower()
    ordinal = entry.get("ordinal")
    attrs = _entry_attrs(entry, attrs)
    candidates: list[str] = []
    idx = (ordinal or 0) + 1

    if attrs.get("id"):
        candidates.append(f"//*[@id='{attrs['id']}']")
    if attrs.get("data-testid"):
        candidates.append(f"//*[@data-testid='{attrs['data-testid']}']")

    if role == "heading":
        level = _heading_level_from_tag(tag)
        htag = f"h{level}" if level else tag or "h1"
        candidates.append(f"//main//{htag}[{idx}]")
        candidates.append(f"//{htag}[{idx}]")
    elif role == "paragraph":
        candidates.append(f"//main//p[{idx}]")
        candidates.append(f"//p[{idx}]")
    elif role == "list":
        list_tag = tag if tag in ("ul", "ol") else "ul"
        candidates.append(f"//main//{list_tag}[{idx}]")
        candidates.append(f"//{list_tag}[{idx}]")
    elif role == "listitem":
        candidates.append(f"//main//li[{idx}]")
        candidates.append(f"//li[{idx}]")
    elif role == "contentblock":
        block_tag = tag.split(".")[-1] if "." in tag else (tag or "motion.div")
        if block_tag in ("div", "motion.div"):
            candidates.append(f"(//main//motion.div | //main//motion-div | //main//div)[{idx}]")
        candidates.append(f"//main//motion.div[{idx}]")
        candidates.append(f"//main//div[{idx}]")
    elif role == "link":
        href = (attrs.get("href") or "").strip()
        if href and len(href) <= 200:
            esc = href.replace("'", "&apos;")
            candidates.append(f"//a[@href='{esc}']")
        candidates.append(f"(//main//a[@href])[{idx}]")
    elif role == "button":
        candidates.append(f"(//main//button)[{idx}]")
        candidates.append(f"(//button)[{idx}]")
    elif tag:
        candidates.append(f"//main//{tag}[{idx}]")
        candidates.append(f"//{tag}[{idx}]")

    return candidates


_XPATH_FROM_ELEMENT_JS = """(el) => {
    if (!el || el.nodeType !== 1) return '';
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && node !== document.documentElement) {
        let index = 1;
        let sibling = node.previousElementSibling;
        while (sibling) {
            if (sibling.tagName === node.tagName) index += 1;
            sibling = sibling.previousElementSibling;
        }
        parts.unshift(`${node.tagName.toLowerCase()}[${index}]`);
        node = node.parentElement;
        if (parts.length > 8) break;
    }
    return parts.length ? '//' + parts.join('/') : '';
}"""


async def _dom_attrs_for_entry(page: Page, entry: dict[str, Any]) -> dict[str, str]:
    """Resolve element via semantic locator chain, then read stable DOM attributes."""
    hints = _entry_attrs(entry, {})
    if hints.get("structural_css"):
        return hints
    for expr in _playwright_candidate_chain(entry, hints):
        loc = _resolve_playwright_locator(page, expr)
        if not loc:
            continue
        try:
            if await loc.count() == 0:
                continue
            attrs = await loc.first.evaluate(
                """(el) => ({
                    id: el.id || '',
                    tag: el.tagName.toLowerCase(),
                    name: el.getAttribute('name') || '',
                    'aria-label': el.getAttribute('aria-label') || '',
                    'data-testid': el.getAttribute('data-testid') || el.getAttribute('data-test-id') || '',
                    href: el.getAttribute('href') || '',
                })"""
            )
            if isinstance(attrs, dict):
                return attrs
        except Exception:
            continue
    return {}


async def _pick_first_valid(
    page: Page,
    candidates: list[str],
    validator: Callable[[Page, str], Awaitable[bool]],
) -> str:
    for candidate in candidates:
        if await validator(page, candidate):
            return candidate
    return ""


async def _attach_selector_to_entry(page: Page, entry: dict[str, Any]) -> None:
    """Attach hybrid semantic playwright + structural css + positional xpath."""
    attrs = await _dom_attrs_for_entry(page, entry)
    if attrs.get("tag"):
        entry["tag"] = attrs["tag"]

    pw_chain = _playwright_candidate_chain(entry, attrs)
    css_chain = _css_candidate_chain(entry, attrs)
    xpath_chain = _structural_xpath_candidates(entry, attrs)

    entry["playwright"] = await _pick_first_valid(page, pw_chain, _validate_playwright)
    entry["css"] = await _pick_first_valid(page, css_chain, _validate_css)
    entry["selector"] = entry["css"] or entry["playwright"] or ROLE_TO_TAG.get(entry.get("role", ""), "*")
    entry["xpath"] = await _pick_first_valid(page, xpath_chain, _validate_xpath)

    if not entry["xpath"] and entry["playwright"]:
        loc = _resolve_playwright_locator(page, entry["playwright"])
        if loc:
            try:
                if await loc.count() > 0:
                    xpath = await loc.first.evaluate(_XPATH_FROM_ELEMENT_JS)
                    if xpath and await _validate_xpath(page, xpath):
                        entry["xpath"] = xpath
            except Exception:
                pass


_ARIA_SNAPSHOT_ROLE_RE = re.compile(
    r"^\s*-\s+"
    r"(link|button|textbox|checkbox|radio|combobox|searchbox|menuitem|"
    r"menuitemcheckbox|menuitemradio|tab|switch|slider|option|spinbutton|"
    r"heading|paragraph|statictext|list|listitem)"
    r'\s+"([^"]*)"',
    re.IGNORECASE,
)


def _registry_entry_from_role_name(
    el_id: str,
    role: str,
    name: str,
    *,
    tag: str = "",
    enabled: bool = True,
    checked: bool | None = None,
    priority_scale: float = 1.0,
) -> dict[str, Any]:
    return {
        "id": el_id,
        "tag": tag or ROLE_TO_TAG.get(role, ""),
        "role": role,
        "text": name[:200],
        "selector": "",
        "css": "",
        "playwright": "",
        "xpath": "",
        "action": infer_actions(role),
        "visible": True,
        "state": {
            "enabled": enabled,
            "checked": bool(checked) if checked is not None else False,
        },
        "priority": round(_priority_score(role, name) * priority_scale, 2),
    }


async def _legacy_accessibility_snapshot(page: Page) -> dict[str, Any] | None:
    """Playwright <1.58: page.accessibility.snapshot(). Removed in 1.58+."""
    accessibility = getattr(page, "accessibility", None)
    if accessibility is None:
        return None
    try:
        return await accessibility.snapshot()
    except Exception:
        return None


async def _aria_snapshot_yaml_nodes(page: Page) -> list[dict[str, Any]]:
    """Playwright 1.49+: parse locator/page aria_snapshot() YAML for interactive roles."""
    raw = ""
    try:
        if hasattr(page, "aria_snapshot"):
            raw = await page.aria_snapshot()
        else:
            raw = await page.locator("body").aria_snapshot()
    except Exception:
        return []
    if not raw:
        return []
    nodes: list[dict[str, Any]] = []
    for line in raw.splitlines():
        match = _ARIA_SNAPSHOT_ROLE_RE.match(line)
        if not match:
            continue
        role = match.group(1).lower()
        if role not in REGISTRY_ROLES:
            continue
        nodes.append({"role": role, "name": match.group(2).strip()})
    return nodes


_DOM_EXTRACT_HELPERS_JS = """
function structuralCss(el) {
    if (!el || el.nodeType !== 1) return '';
    if (el.id) return '#' + CSS.escape(el.id);
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && node !== document.documentElement) {
        let part = node.tagName.toLowerCase();
        if (node.id) {
            parts.unshift('#' + CSS.escape(node.id));
            break;
        }
        const parent = node.parentElement;
        if (parent) {
            const same = Array.from(parent.children).filter((c) => c.tagName === node.tagName);
            if (same.length > 1) {
                part += `:nth-of-type(${same.indexOf(node) + 1})`;
            }
        }
        parts.unshift(part);
        node = parent;
        if (parts.length >= 6) break;
    }
    return parts.join(' > ');
}
function tagNameLower(el) {
    return (el.tagName || '').toLowerCase();
}
function isVisible(el) {
    const r = el.getBoundingClientRect();
    return r.width > 0 || r.height > 0;
}
"""


def _dom_eval_script(body: str) -> str:
    """Wrap helper declarations + body in one Playwright-evaluable arrow function."""
    return "() => {\n" + _DOM_EXTRACT_HELPERS_JS.strip() + "\n" + body.strip() + "\n}"


async def _extract_content_dom_nodes(page: Page) -> list[dict[str, Any]]:
    """Headings, paragraphs, lists, and content-rich divs for scrape fields."""
    return await page.evaluate(
        _dom_eval_script("""
            const MAX = 120;
            const seen = new Set();
            const out = [];
            const ordinals = { heading: {}, paragraph: {}, list: {}, listitem: {}, contentblock: {} };

            function bump(role, tag) {
                if (!ordinals[role][tag]) ordinals[role][tag] = 0;
                return ordinals[role][tag]++;
            }

            const headingTags = ['h1','h2','h3','h4','h5','h6'];
            for (const tag of headingTags) {
                for (const el of document.querySelectorAll(tag)) {
                    if (out.length >= MAX || !isVisible(el)) continue;
                    const text = (el.innerText || '').trim().slice(0, 200);
                    if (text.length < 2) continue;
                    const key = 'heading|' + tag + '|' + text;
                    if (seen.has(key)) continue;
                    seen.add(key);
                    out.push({
                        role: 'heading',
                        name: text,
                        tag,
                        ordinal: bump('heading', tag),
                        structural_css: structuralCss(el),
                        disabled: false,
                    });
                }
            }

            for (const el of document.querySelectorAll('p')) {
                if (out.length >= MAX || !isVisible(el)) continue;
                const text = (el.innerText || '').trim().slice(0, 200);
                if (text.length < 2) continue;
                const key = 'paragraph|' + text;
                if (seen.has(key)) continue;
                seen.add(key);
                out.push({
                    role: 'paragraph',
                    name: text,
                    tag: 'p',
                    ordinal: bump('paragraph', 'p'),
                    structural_css: structuralCss(el),
                    disabled: false,
                });
            }

            for (const el of document.querySelectorAll('ul, ol')) {
                if (out.length >= MAX || !isVisible(el)) continue;
                const items = Array.from(el.querySelectorAll(':scope > li'))
                    .map((li) => (li.innerText || '').trim())
                    .filter((t) => t.length > 0);
                if (items.length === 0) continue;
                const text = items.join(' · ').slice(0, 200);
                const tag = tagNameLower(el);
                const key = 'list|' + tag + '|' + text.slice(0, 80);
                if (seen.has(key)) continue;
                seen.add(key);
                out.push({
                    role: 'list',
                    name: text,
                    tag,
                    ordinal: bump('list', tag),
                    structural_css: structuralCss(el),
                    item_count: items.length,
                    disabled: false,
                });
            }

            for (const el of document.querySelectorAll('ul > li, ol > li')) {
                if (out.length >= MAX || !isVisible(el)) continue;
                const text = (el.innerText || '').trim().slice(0, 200);
                if (text.length < 2) continue;
                const key = 'listitem|' + text;
                if (seen.has(key)) continue;
                seen.add(key);
                out.push({
                    role: 'listitem',
                    name: text,
                    tag: 'li',
                    ordinal: bump('listitem', 'li'),
                    structural_css: structuralCss(el),
                    disabled: false,
                });
            }

            const blockSel = 'motion.div, motion-div, div';
            for (const el of document.querySelectorAll(blockSel)) {
                if (out.length >= MAX || !isVisible(el)) continue;
                const text = (el.innerText || '').trim().slice(0, 200);
                if (text.length < 12) continue;
                const hasList = el.querySelector('ul, ol');
                const hasHeading = el.querySelector('h1,h2,h3,h4,h5,h6');
                if (!hasList && !hasHeading && text.length < 40) continue;
                const childBlocks = el.querySelectorAll(':scope > div, :scope > motion.div').length;
                if (childBlocks > 4 && text.length < 60) continue;
                const tag = tagNameLower(el);
                const key = 'contentblock|' + tag + '|' + text.slice(0, 60);
                if (seen.has(key)) continue;
                seen.add(key);
                out.push({
                    role: 'contentblock',
                    name: text.slice(0, 200),
                    tag,
                    ordinal: bump('contentblock', tag),
                    structural_css: structuralCss(el),
                    disabled: false,
                });
            }
            return out;
        """)
    )


async def _extract_interactive_dom_nodes(page: Page) -> list[dict[str, Any]]:
    """Primary extraction for Playwright 1.58+ (DOM + computed roles + ordinals)."""
    return await page.evaluate(
        _dom_eval_script("""
            const MAX = 200;
            const roleOrdinals = {};
            function nextOrdinal(role) {
                roleOrdinals[role] = (roleOrdinals[role] || 0);
                return roleOrdinals[role]++;
            }
            function inferRole(el) {
                const explicit = (el.getAttribute('role') || '').toLowerCase();
                if (explicit) return explicit;
                const tag = tagNameLower(el);
                if (tag === 'a' && el.getAttribute('href')) return 'link';
                if (tag === 'button') return 'button';
                if (tag === 'select') return 'combobox';
                if (tag === 'textarea') return 'textbox';
                if (tag === 'input') {
                    const t = (el.type || 'text').toLowerCase();
                    if (t === 'checkbox') return 'checkbox';
                    if (t === 'radio') return 'radio';
                    if (t === 'submit' || t === 'button') return 'button';
                    if (t === 'search') return 'searchbox';
                    return 'textbox';
                }
                return tag;
            }
            function labelOf(el) {
                return (
                    el.getAttribute('aria-label') ||
                    el.getAttribute('title') ||
                    el.getAttribute('placeholder') ||
                    el.getAttribute('alt') ||
                    (el.labels && el.labels[0] && el.labels[0].innerText) ||
                    el.innerText ||
                    el.value ||
                    ''
                ).trim().slice(0, 120);
            }
            const sel = [
                'a[href]',
                'button',
                'input:not([type="hidden"])',
                'select',
                'textarea',
                '[role="button"]',
                '[role="link"]',
                '[role="tab"]',
                '[role="checkbox"]',
                '[role="radio"]',
                '[role="switch"]',
                '[role="combobox"]',
                '[role="searchbox"]',
            ].join(', ');
            const seen = new Set();
            const out = [];
            for (const el of document.querySelectorAll(sel)) {
                if (out.length >= MAX || !isVisible(el)) continue;
                const role = inferRole(el);
                const name = labelOf(el);
                const href = el.getAttribute('href') || '';
                const key = role + '|' + name + '|' + href;
                if (seen.has(key) && role !== 'textbox' && role !== 'checkbox' && role !== 'button') continue;
                seen.add(key);
                const node = {
                    role,
                    name,
                    tag: tagNameLower(el),
                    ordinal: nextOrdinal(role),
                    structural_css: structuralCss(el),
                    dom_id: el.id || '',
                    disabled: !!el.disabled,
                    checked: !!el.checked,
                };
                if (href) node.href = href;
                out.push(node);
            }
            return out;
        """)
    )


def _walk_legacy_a11y_tree(
    node: dict[str, Any] | None,
    *,
    elements: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    seen_keys: set[tuple[str, str]],
    counter: list[int],
) -> None:
    if not node or counter[0] >= MAX_REGISTRY_ELEMENTS:
        return
    role = (node.get("role") or "").lower()
    name = (node.get("name") or "").strip()
    if role in REGISTRY_ROLES:
        dedupe_key = (role, name)
        if dedupe_key not in seen_keys or role in ("textbox", "checkbox", "radio", "paragraph"):
            seen_keys.add(dedupe_key)
            el_id = f"el_{counter[0]}"
            counter[0] += 1
            checked = node.get("checked")
            entry = _registry_entry_from_role_name(
                el_id,
                role,
                name,
                enabled=not bool(node.get("disabled")),
                checked=checked if checked is not None else None,
            )
            elements.append(entry)
            cache[el_id] = entry
    for child in node.get("children") or []:
        if counter[0] >= MAX_REGISTRY_ELEMENTS:
            break
        _walk_legacy_a11y_tree(
            child,
            elements=elements,
            cache=cache,
            seen_keys=seen_keys,
            counter=counter,
        )


def _append_registry_nodes(
    source_nodes: list[dict[str, Any]],
    *,
    elements: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    seen_keys: set[tuple[str, str]],
    counter: list[int],
    priority_scale: float = 1.0,
) -> None:
    role_map = {
        "a": "link",
        "button": "button",
        "input": "textbox",
        "select": "combobox",
        "textarea": "textbox",
    }
    for node in source_nodes:
        if counter[0] >= MAX_REGISTRY_ELEMENTS:
            break
        raw_role = (node.get("role") or "").lower()
        role = role_map.get(raw_role, raw_role)
        if role not in REGISTRY_ROLES:
            continue
        name = (node.get("name") or node.get("text") or "").strip()
        dedupe_key = (role, name)
        if dedupe_key in seen_keys and role not in ("textbox", "checkbox", "radio", "paragraph"):
            continue
        seen_keys.add(dedupe_key)
        el_id = f"el_{counter[0]}"
        counter[0] += 1
        entry = _registry_entry_from_role_name(
            el_id,
            role,
            name,
            tag=node.get("tag") or "",
            enabled=not bool(node.get("disabled")),
            checked=node.get("checked"),
            priority_scale=priority_scale,
        )
        if node.get("ordinal") is not None:
            entry["ordinal"] = int(node["ordinal"])
        if node.get("href"):
            entry["href"] = str(node["href"])
        if node.get("structural_css"):
            entry["structural_css"] = str(node["structural_css"])
        if node.get("dom_id"):
            entry["dom_id"] = str(node["dom_id"])
        if node.get("item_count") is not None:
            entry["item_count"] = int(node["item_count"])
        elements.append(entry)
        cache[el_id] = entry


async def build_element_registry(page: Page) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Build a flattened interaction graph from accessibility + DOM sources.
    Playwright 1.58+ removed page.accessibility; uses aria_snapshot + DOM query.
    """
    elements: list[dict[str, Any]] = []
    cache: dict[str, dict[str, Any]] = {}
    seen_keys: set[tuple[str, str]] = set()
    counter = [0]

    legacy_snapshot = await _legacy_accessibility_snapshot(page)
    if legacy_snapshot:
        _walk_legacy_a11y_tree(
            legacy_snapshot,
            elements=elements,
            cache=cache,
            seen_keys=seen_keys,
            counter=counter,
        )

    aria_nodes = await _aria_snapshot_yaml_nodes(page)
    _append_registry_nodes(
        aria_nodes,
        elements=elements,
        cache=cache,
        seen_keys=seen_keys,
        counter=counter,
        priority_scale=1.0,
    )

    dom_nodes = await _extract_interactive_dom_nodes(page)
    _append_registry_nodes(
        dom_nodes,
        elements=elements,
        cache=cache,
        seen_keys=seen_keys,
        counter=counter,
        priority_scale=0.95,
    )

    content_nodes = await _extract_content_dom_nodes(page)
    _append_registry_nodes(
        content_nodes,
        elements=elements,
        cache=cache,
        seen_keys=seen_keys,
        counter=counter,
        priority_scale=0.85,
    )

    for entry in elements:
        await _attach_selector_to_entry(page, entry)

    elements.sort(key=lambda e: e.get("priority", 0), reverse=True)
    return elements, cache


def _locator_for_registry_entry(page: Page, entry: dict[str, Any]):
    pw = entry.get("playwright") or ""
    if pw:
        loc = _resolve_playwright_locator(page, pw)
        if loc:
            return loc
    css = entry.get("css") or entry.get("selector") or ""
    if css and not css.startswith("text="):
        return page.locator(css)
    xpath = entry.get("xpath") or ""
    if xpath:
        return page.locator(f"xpath={xpath}")
    return None


# ---------------------------------------------------------------------------
# Selector generation
# ---------------------------------------------------------------------------


def _playwright_candidates(info: dict[str, Any]) -> list[str]:
    """Build Playwright locator expression strings in priority order."""
    candidates: list[str] = []
    tag = (info.get("tag") or "").lower()
    text = (info.get("text") or "").strip()
    label = (info.get("label") or info.get("ariaLabel") or "").strip()
    placeholder = (info.get("placeholder") or "").strip()
    role = (info.get("role") or "").strip()
    name_attr = (info.get("name") or "").strip()
    test_id = (info.get("testId") or "").strip()

    implicit_roles = {
        "button": "button",
        "a": "link",
        "h1": "heading",
        "h2": "heading",
        "h3": "heading",
        "h4": "heading",
        "h5": "heading",
        "h6": "heading",
        "input": "textbox",
        "textarea": "textbox",
        "select": "combobox",
        "img": "img",
    }
    effective_role = role or implicit_roles.get(tag, "")

    if test_id:
        candidates.append(f"get_by_test_id({test_id!r})")

    level = _heading_level_from_tag(tag)
    if effective_role == "heading" and level is not None:
        candidates.append(f"get_by_role('heading', level={level}).first")
        candidates.append(f"locator('main h{level}')")
        candidates.append(f"locator('h{level}').first")

    href = (info.get("href") or "").strip()
    if effective_role == "link" and href:
        candidates.append(f"locator({repr(f'a[href={href!r}]')})")

    if effective_role == "button":
        candidates.append("get_by_role('button').first")

    if effective_role == "paragraph":
        candidates.append("get_by_role('paragraph').first")
        candidates.append("locator('main p').first")

    if label:
        candidates.append(f"get_by_label({label!r})")
    if placeholder:
        candidates.append(f"get_by_placeholder({placeholder!r})")
    if name_attr and tag == "input":
        candidates.append(f"locator('input[name={name_attr!r}]')")

    if effective_role and effective_role not in EXTRACTABLE_CONTENT_ROLES:
        candidates.append(f"get_by_role({effective_role!r}).first")

    # Text-based locators last (brittle — avoid for registry defaults)
    if effective_role and text and effective_role not in EXTRACTABLE_CONTENT_ROLES:
        candidates.append(f"get_by_role({effective_role!r}, name={text!r})")
    if text and len(text) <= 80:
        candidates.append(f"get_by_text({text!r}, exact=True)")

    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _css_candidates(info: dict[str, Any]) -> list[str]:
    css = (info.get("css") or "").strip()
    if not css:
        return []
    return [css]


def _xpath_candidates(info: dict[str, Any]) -> list[str]:
    xpath = (info.get("xpath") or "").strip()
    if not xpath:
        return []
    return [xpath]


def build_selector_bundle(info: dict[str, Any]) -> dict[str, str]:
    """Return best validated playwright/css/xpath strings (may be empty)."""
    return {
        "playwright": "",
        "css": "",
        "xpath": "",
        "_candidates": {
            "playwright": _playwright_candidates(info),
            "css": _css_candidates(info),
            "xpath": _xpath_candidates(info),
        },
    }


async def _validate_playwright(page: Page, expr: str) -> bool:
    loc = _resolve_playwright_locator(page, expr)
    if loc is None:
        return False
    try:
        return await loc.count() > 0
    except Exception:
        return False


async def _validate_css(page: Page, selector: str) -> bool:
    try:
        return await page.locator(selector).count() > 0
    except Exception:
        return False


async def _validate_xpath(page: Page, xpath: str) -> bool:
    try:
        return await page.locator(f"xpath={xpath}").count() > 0
    except Exception:
        return False


def _resolve_playwright_locator(page: Page, expr: str):
    """Map stored playwright expression strings to Playwright locator objects."""
    expr = (expr or "").strip()
    if not expr:
        return None

    role_level = re.match(
        r"get_by_role\(\s*['\"]([^'\"]+)['\"]"
        r"(?:\s*,\s*level\s*=\s*(\d+))?\s*\)"
        r"(?:\.(first|nth)\((\d+)\))?\s*$",
        expr,
    )
    if role_level:
        role, level_str, chain, chain_arg = role_level.groups()
        kwargs: dict[str, Any] = {}
        if level_str:
            kwargs["level"] = int(level_str)
        loc = page.get_by_role(role, **kwargs)
        if chain == "first":
            return loc.first
        if chain == "nth" and chain_arg is not None:
            return loc.nth(int(chain_arg))
        return loc

    role_named = re.match(
        r"get_by_role\(\s*['\"]([^'\"]+)['\"]\s*,\s*name\s*=\s*(.+)\)"
        r"(?:\.(first|nth)\((\d+)\))?\s*$",
        expr,
    )
    if role_named:
        role, name_expr, chain, chain_arg = role_named.groups()
        name = _literal_arg(name_expr)
        loc = page.get_by_role(role, name=name)
        if chain == "first":
            return loc.first
        if chain == "nth" and chain_arg is not None:
            return loc.nth(int(chain_arg))
        return loc

    label_match = re.match(r"get_by_label\((.+)\)$", expr)
    if label_match:
        return page.get_by_label(_literal_arg(label_match.group(1)))

    placeholder_match = re.match(r"get_by_placeholder\((.+)\)$", expr)
    if placeholder_match:
        return page.get_by_placeholder(_literal_arg(placeholder_match.group(1)))

    test_id_match = re.match(r"get_by_test_id\((.+)\)$", expr)
    if test_id_match:
        return page.get_by_test_id(_literal_arg(test_id_match.group(1)))

    text_exact = re.match(r"get_by_text\((.+),\s*exact=True\)$", expr)
    if text_exact:
        return page.get_by_text(_literal_arg(text_exact.group(1)), exact=True)

    text_match = re.match(r"get_by_text\((.+)\)$", expr)
    if text_match:
        return page.get_by_text(_literal_arg(text_match.group(1)))

    nth_match = re.match(r"locator\((.+)\)\.nth\((\d+)\)\s*$", expr)
    if nth_match:
        return page.locator(_literal_arg(nth_match.group(1))).nth(int(nth_match.group(2)))

    loc_first = re.match(r"locator\((.+)\)\.first\s*$", expr)
    if loc_first:
        return page.locator(_literal_arg(loc_first.group(1))).first

    loc_match = re.match(r"locator\((.+)\)\s*$", expr)
    if loc_match:
        return page.locator(_literal_arg(loc_match.group(1)))

    return None


def _selector_fallback_chain(entry: dict[str, Any]) -> list[str]:
    preferred = (entry.get("preferred") or "playwright").strip().lower()
    order = {
        "playwright": ("playwright", "css", "xpath"),
        "css": ("css", "playwright", "xpath"),
        "xpath": ("xpath", "playwright", "css"),
    }
    return list(order.get(preferred, order["playwright"]))


async def _first_matched_text_async(loc) -> str:
    try:
        if await loc.count() > 0:
            return (await loc.first.inner_text(timeout=10_000) or "").strip()
    except Exception:
        return ""
    return ""


async def _locator_for_kind(page: Page, kind: str, entry: dict[str, Any]):
    if kind == "playwright":
        expr = entry.get("playwright") or ""
        return _resolve_playwright_locator(page, expr) if expr else None
    if kind == "css":
        css = entry.get("css") or ""
        return page.locator(css) if css else None
    if kind == "xpath":
        xpath = entry.get("xpath") or ""
        return page.locator(f"xpath={xpath}") if xpath else None
    return None


async def extract_text_from_selector_entry(
    page: Page,
    entry: dict[str, Any],
) -> tuple[bool, str]:
    """Try preferred locator kind, then fallbacks (matches frontend selectorFallbackChain)."""
    for kind in _selector_fallback_chain(entry):
        loc = await _locator_for_kind(page, kind, entry)
        if not loc:
            continue
        text = await _first_matched_text_async(loc)
        if text:
            return True, text
        try:
            if await loc.count() > 0:
                return True, ""
        except Exception:
            continue
    return False, ""


async def highlight_selector_entry(page: Page, entry: dict[str, Any] | None) -> None:
    """Outline the first matching element, or clear highlights when entry is empty."""
    await page.evaluate(
        """() => {
            document.querySelectorAll('[data-ruzivo-highlight="1"]').forEach((el) => {
                el.removeAttribute('data-ruzivo-highlight');
                if (el.__ruzivoPrevOutline !== undefined) {
                    el.style.outline = el.__ruzivoPrevOutline;
                } else {
                    el.style.outline = '';
                }
            });
        }"""
    )
    if not entry:
        return

    for kind in _selector_fallback_chain(entry):
        loc = await _locator_for_kind(page, kind, entry)
        if not loc:
            continue
        try:
            if await loc.count() == 0:
                continue
            await loc.first.evaluate(
                """(el) => {
                    el.__ruzivoPrevOutline = el.style.outline;
                    el.setAttribute('data-ruzivo-highlight', '1');
                    el.style.outline = '2px solid #1976d2';
                    el.style.outlineOffset = '1px';
                }"""
            )
            return
        except Exception:
            continue


async def resolve_validated_selectors(page: Page, info: dict[str, Any]) -> dict[str, str]:
    """Pick first locator of each type that matches at least one element."""
    bundle = build_selector_bundle(info)
    candidates = bundle.pop("_candidates")

    for expr in candidates["playwright"]:
        if await _validate_playwright(page, expr):
            bundle["playwright"] = expr
            break

    for sel in candidates["css"]:
        if await _validate_css(page, sel):
            bundle["css"] = sel
            break

    for xp in candidates["xpath"]:
        if await _validate_xpath(page, xp):
            bundle["xpath"] = xp
            break

    return bundle


# ---------------------------------------------------------------------------
# Playwright session (interactive WebSocket)
# ---------------------------------------------------------------------------


@dataclass
class ScraperSession:
    session_id: str
    context: BrowserContext
    page: Page
    navigating: bool = False
    last_activity: float = field(default_factory=time.time)
    element_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    registry_elements: list[dict[str, Any]] = field(default_factory=list)

    def touch(self) -> None:
        self.last_activity = time.time()

    def get_element(self, target_id: str) -> dict[str, Any]:
        entry = self.element_cache.get(target_id)
        if not entry:
            raise ValueError(f"Unknown target_id: {target_id}")
        return entry

    async def rebuild_element_registry(self) -> dict[str, Any]:
        """Refresh interaction graph after navigation or actions."""
        self.touch()
        elements, cache = await build_element_registry(self.page)
        self.registry_elements = elements
        self.element_cache = cache
        scraper_debug(
            "registry:built",
            self.session_id,
            count=len(elements),
        )
        return make_element_registry_message(elements)

    async def open_url(self, url: str) -> None:
        self.touch()
        self.navigating = True
        scraper_debug("open_url:start", self.session_id, url=url)
        try:
            await self.page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=NAVIGATION_TIMEOUT_MS,
            )
            scraper_debug(
                "open_url:done",
                self.session_id,
                final_url=self.page.url,
            )
        except Exception as exc:
            scraper_debug(
                "open_url:FAILED",
                self.session_id,
                error=type(exc).__name__,
                detail=str(exc)[:200],
            )
            raise
        finally:
            self.navigating = False

    async def _gather_scroll(self) -> dict[str, float]:
        try:
            data = await self.page.evaluate(
                """() => ({
                    x: window.scrollX,
                    y: window.scrollY,
                    max_y: Math.max(0, document.documentElement.scrollHeight - window.innerHeight),
                })"""
            )
            return {
                "x": float(data.get("x", 0)),
                "y": float(data.get("y", 0)),
                "max_y": float(data.get("max_y", 0)),
            }
        except Exception:
            return {"x": 0, "y": 0, "max_y": 0}

    async def _gather_page_summary(self) -> dict[str, bool]:
        try:
            return await self.page.evaluate(
                """() => ({
                    is_spa: typeof window.history?.pushState === 'function',
                    has_forms: !!document.querySelector('form'),
                    has_tables: !!document.querySelector('table'),
                    has_pagination: !!(
                        document.querySelector('.pagination, [class*="pagination"], nav[aria-label*="page" i]')
                    ),
                })"""
            )
        except Exception:
            return {
                "is_spa": False,
                "has_forms": False,
                "has_tables": False,
                "has_pagination": False,
            }

    async def page_context(self) -> dict[str, Any]:
        """Lightweight page state snapshot (Layer A)."""
        self.touch()
        title = ""
        ready_state = "unknown"
        try:
            title = await self.page.title()
        except Exception:
            pass
        try:
            ready_state = await self.page.evaluate("() => document.readyState")
        except Exception:
            pass
        return make_page_context_message(
            url=self.page.url,
            title=title,
            scroll=await self._gather_scroll(),
            ready_state=ready_state,
            page_summary=await self._gather_page_summary(),
        )

    async def resolve_element(self, target_id: str) -> dict[str, Any]:
        """On-demand resolution of a registry node (Layer C)."""
        entry = self.get_element(target_id)
        return make_element_resolved_message(entry)

    async def highlight_target(self, target_id: str | None) -> None:
        if not target_id:
            await highlight_selector_entry(self.page, None)
            return
        entry = self.get_element(target_id)
        selector_entry = {
            "preferred": "playwright" if entry.get("playwright") else "css",
            "playwright": entry.get("playwright") or "",
            "css": entry.get("css") or entry.get("selector") or "",
            "xpath": entry.get("xpath") or "",
        }
        await highlight_selector_entry(self.page, selector_entry)

    async def select_element_for_scrape(self, target_id: str) -> dict[str, Any]:
        """Map registry node to validated selector bundle for scrape config."""
        entry = self.get_element(target_id)
        info = {
            "tag": entry.get("tag") or "",
            "text": entry.get("text") or "",
            "role": entry.get("role") or "",
            "css": entry.get("css") or entry.get("selector") or "",
            "xpath": entry.get("xpath") or "",
        }
        selectors = {
            "playwright": entry.get("playwright") or "",
            "css": entry.get("css") or entry.get("selector") or "",
            "xpath": entry.get("xpath") or "",
        }
        if not any(selectors.values()):
            selectors = await resolve_validated_selectors(self.page, info)
        elif not selectors["xpath"]:
            validated = await resolve_validated_selectors(self.page, info)
            selectors["xpath"] = validated.get("xpath") or ""
        return make_selector_message(info, selectors)

    async def execute_action(
        self,
        action: str,
        target_id: str,
        *,
        value: str = "",
    ) -> dict[str, Any]:
        """Execute click / extract / type via stable selector (ID-based)."""
        self.touch()
        entry = self.get_element(target_id)
        loc = _locator_for_registry_entry(self.page, entry)
        if not loc:
            raise ValueError(f"Could not resolve selector for {target_id}")

        action = (action or "").strip().lower()
        if action == "click":
            await loc.first.click(timeout=10_000)
            await asyncio.sleep(0.3)
            await self.rebuild_element_registry()
            return make_action_result_message(
                True,
                action="click",
                target_id=target_id,
                url=self.page.url,
            )

        if action == "extract":
            text = await _first_matched_text_async(loc)
            return make_action_result_message(
                True,
                action="extract",
                target_id=target_id,
                text=text,
            )

        if action == "type":
            if not value:
                raise ValueError("value is required for type action.")
            await loc.first.fill(value, timeout=10_000)
            return make_action_result_message(
                True,
                action="type",
                target_id=target_id,
                text=value,
            )

        raise ValueError(f"Unsupported action: {action}")

    async def close(self) -> None:
        try:
            await self.page.close()
        except Exception:
            pass
        try:
            await self.context.close()
        except Exception:
            pass


class PlaywrightSessionManager:
    """Single shared Chromium browser; one context per interactive session."""

    _instance: PlaywrightSessionManager | None = None

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._sessions: dict[str, ScraperSession] = {}
        self._lock = asyncio.Lock()

    @classmethod
    def get(cls) -> PlaywrightSessionManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    async def _ensure_browser(self) -> Browser:
        if self._browser and self._browser.is_connected():
            return self._browser
        scraper_debug("browser:launch_start")
        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception:
                pass
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=True,
            args=["--disable-dev-shm-usage", "--no-sandbox"],
        )
        scraper_debug("browser:launch_done")
        return self._browser

    async def _route_handler(self, route) -> None:
        if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
            await route.abort()
        else:
            await route.continue_()

    async def create_session(
        self,
        session_id: str | int | None = None,
        *,
        block_resources: bool = False,
    ) -> ScraperSession:
        session_id = normalize_session_id(session_id)
        async with self._lock:
            if session_id in self._sessions:
                scraper_debug("session:reuse", session_id)
                return self._sessions[session_id]

            scraper_debug("session:create_start", session_id)
            await self.cleanup_idle()

            browser = await self._ensure_browser()
            context = await browser.new_context(viewport=VIEWPORT)
            if block_resources:
                await context.route("**/*", self._route_handler)
            page = await context.new_page()

            session = ScraperSession(
                session_id=session_id,
                context=context,
                page=page,
            )
            self._sessions[session_id] = session
            scraper_debug("session:create_done", session_id)
            return session

    async def get_session(self, session_id: str) -> ScraperSession | None:
        return self._sessions.get(session_id)

    async def destroy_session(self, session_id: str) -> None:
        scraper_debug("session:destroy", session_id)
        async with self._lock:
            session = self._sessions.pop(session_id, None)
        if session:
            await session.close()

    async def cleanup_idle(self) -> None:
        now = time.time()
        stale = [
            sid
            for sid, session in list(self._sessions.items())
            if now - session.last_activity > IDLE_TIMEOUT_SEC
        ]
        for sid in stale:
            logger.info("Cleaning idle scraper session %s", sid)
            await self.destroy_session(sid)

    async def shutdown(self) -> None:
        async with self._lock:
            for sid in list(self._sessions.keys()):
                await self.destroy_session(sid)
            self._sessions.clear()
            if self._browser:
                await self._browser.close()
                self._browser = None
            if self._playwright:
                await self._playwright.stop()
                self._playwright = None


def get_session_manager() -> PlaywrightSessionManager:
    return PlaywrightSessionManager.get()


# ---------------------------------------------------------------------------
# Pipeline scrape (sync — workflow execution)
# ---------------------------------------------------------------------------


def _first_matched_text(loc) -> str:
    """Return inner text of the first match when count > 0."""
    if loc.count() > 0:
        return (loc.first.inner_text(timeout=10_000) or "").strip()
    return ""


def _extract_text_sync(page, selector_entry: dict[str, Any]) -> str:
    preferred = (selector_entry.get("preferred") or "").strip().lower()

    def try_playwright() -> str:
        pw = selector_entry.get("playwright") or ""
        if not pw:
            return ""
        loc = _resolve_playwright_locator(page, pw)
        if loc:
            return _first_matched_text(loc)
        return ""

    def try_css() -> str:
        css = selector_entry.get("css") or ""
        if not css:
            return ""
        return _first_matched_text(page.locator(css))

    def try_xpath() -> str:
        xpath = selector_entry.get("xpath") or ""
        if not xpath:
            return ""
        return _first_matched_text(page.locator(f"xpath={xpath}"))

    if preferred == "playwright":
        extractors = (try_playwright, try_css, try_xpath)
    elif preferred == "css":
        extractors = (try_css, try_playwright, try_xpath)
    elif preferred == "xpath":
        extractors = (try_xpath, try_playwright, try_css)
    else:
        extractors = (try_playwright, try_css, try_xpath)

    for extract in extractors:
        text = extract()
        if text:
            return text
    return ""


def _execute_scrape_sync(url: str, selectors: list[dict[str, Any]]) -> pd.DataFrame:
    row: dict[str, str] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--disable-dev-shm-usage", "--no-sandbox"],
        )
        context = browser.new_context(viewport=VIEWPORT)

        def route_handler(route):
            if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
                route.abort()
            else:
                route.continue_()

        context.route("**/*", route_handler)
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)

        for entry in selectors:
            name = entry.get("name") or entry.get("field") or "value"
            value = _extract_text_sync(page, entry)
            row[name] = value

        context.close()
        browser.close()

    return pd.DataFrame([row]) if row else pd.DataFrame()


def _build_config_response(url: str | None, selectors: list[dict]) -> dict:
    return {
        "url": url or "",
        "selectors": selectors,
        "configured": bool(url and selectors),
    }


def _build_dataframe_response(node_item: NodeItem, df: pd.DataFrame, url: str) -> dict:
    parquet_doc = _persist_parquet(node_item, df)
    preview_max_rows = resolve_preview_max_rows(node_item.formData)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

    return {
        "url": url,
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


# ---------------------------------------------------------------------------
# Node handler (REST form_data save)
# ---------------------------------------------------------------------------


def scraper(form_data: dict) -> dict:
    """
    Scraper node — persist selector config or run a one-shot scrape.

    Config-only (url + selectors, no execute): returns metadata for the UI.
    execute_scrape=True: headless Playwright extraction → parquet (downstream contract).
    """
    try:
        node_item_id = form_data.get("node_item_id")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")

        node_item = NodeItem.objects.get(id=node_item_id)
        url = (form_data.get("url") or "").strip()
        selectors = form_data.get("selectors") or []

        if form_data.get("execute_scrape") or form_data.get("run_scrape"):
            if not url:
                raise ValueError("URL is required to run scrape.")
            if not selectors:
                raise ValueError("At least one selector is required to run scrape.")
            df = _execute_scrape_sync(url, selectors)
            payload = _build_dataframe_response(node_item, df, url)
            payload["selectors"] = selectors
            return payload

        if not url and not selectors:
            return {}

        return _build_config_response(url, selectors)

    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Scraper error: {exc}") from exc


# Helpers for WebSocket consumer (async)
async def session_open_url(session_id: str | int, url: str) -> ScraperSession:
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must use http or https.")
    manager = get_session_manager()
    session_id = normalize_session_id(session_id)
    session = await manager.get_session(session_id)
    if not session:
        session = await manager.create_session(session_id)
    await session.open_url(url)
    await session.rebuild_element_registry()
    return session


async def session_destroy(session_id: str | int) -> None:
    await get_session_manager().destroy_session(normalize_session_id(session_id))


async def session_touch(session_id: str | int) -> bool:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if session:
        session.touch()
        return True
    return False


async def session_highlight(
    session_id: str | int,
    selector_entry: dict[str, Any] | None,
    *,
    target_id: str | None = None,
) -> None:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if not session:
        raise ValueError("Scraper session not found.")
    if target_id:
        await session.highlight_target(target_id)
    else:
        await highlight_selector_entry(session.page, selector_entry)


async def session_test_selector(
    session_id: str | int,
    selector_entry: dict[str, Any],
) -> dict[str, Any]:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if not session:
        raise ValueError("Scraper session not found.")
    success, text = await extract_text_from_selector_entry(session.page, selector_entry)
    if not success:
        return make_selector_test_message(
            False,
            message="No element matched this selector.",
        )
    return make_selector_test_message(True, text=text)


async def session_page_context(session_id: str | int) -> dict[str, Any]:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if not session:
        raise ValueError("Scraper session not found.")
    return await session.page_context()


async def session_element_registry(session_id: str | int) -> dict[str, Any]:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if not session:
        raise ValueError("Scraper session not found.")
    return await session.rebuild_element_registry()


async def session_resolve_element(session_id: str | int, target_id: str) -> dict[str, Any]:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if not session:
        raise ValueError("Scraper session not found.")
    return await session.resolve_element(target_id)


async def session_execute_action(
    session_id: str | int,
    action: str,
    target_id: str,
    *,
    value: str = "",
) -> dict[str, Any]:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if not session:
        raise ValueError("Scraper session not found.")
    return await session.execute_action(action, target_id, value=value)


async def session_select_element(session_id: str | int, target_id: str) -> dict[str, Any]:
    session = await get_session_manager().get_session(normalize_session_id(session_id))
    if not session:
        raise ValueError("Scraper session not found.")
    return await session.select_element_for_scrape(target_id)
