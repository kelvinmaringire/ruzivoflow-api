"""
WebSocket consumer for interactive scraper sessions (accessibility element registry).

Frontend contract (useScraperProtocol / Scraper.vue):
  ws://host/ws/scraper/session/<session_id>/

  Inbound actions:
    load_url, ping, highlight, test_selector
    get_page_context, get_element_registry
    resolve_element, select_element
    click, extract, type
    (open_url — legacy alias for load_url)

  Outbound types:
    ready, page_context, element_registry, element_resolved, action_result,
    selector, selector_test, status, url_changed, error
"""

import logging

from channels.generic.websocket import AsyncJsonWebsocketConsumer

from node_editor.utils.miscellaneous.scraper import (
    WS_MSG_ERROR,
    WS_MSG_READY,
    WS_MSG_URL_CHANGED,
    get_session_manager,
    make_ready_message,
    make_status_message,
    normalize_inbound_message,
    normalize_selector_payload,
    normalize_session_id,
    scraper_debug,
    session_destroy,
    session_element_registry,
    session_execute_action,
    session_highlight,
    session_open_url,
    session_page_context,
    session_resolve_element,
    session_select_element,
    session_test_selector,
    session_touch,
)

logger = logging.getLogger(__name__)


def _target_id_from_message(message: dict) -> str:
    target_id = (message.get("target_id") or "").strip()
    if not target_id:
        raise ValueError("target_id is required.")
    return target_id


class ScraperSessionConsumer(AsyncJsonWebsocketConsumer):
    """Interactive Playwright session — selector-first, ID-based interaction graph."""

    session_id: str

    async def _ws_out(self, message: dict, label: str) -> None:
        scraper_debug("ws:send", self.session_id, label=label, type=message.get("type", "?"))
        await self.send_json(message)

    async def _get_or_create_session(self):
        manager = get_session_manager()
        session = await manager.get_session(self.session_id)
        if session:
            try:
                await session.page.title()
            except Exception as exc:
                scraper_debug(
                    "ws:stale_session_recreating",
                    self.session_id,
                    error=type(exc).__name__,
                )
                await session_destroy(self.session_id)
                session = None
        if not session:
            session = await manager.create_session(self.session_id)
        return session

    async def _send_page_context(self, label: str = "page_context") -> None:
        try:
            ctx = await session_page_context(self.session_id)
            await self._ws_out(ctx, label)
        except ValueError:
            pass

    async def _send_element_registry(self, label: str = "element_registry") -> None:
        try:
            registry = await session_element_registry(self.session_id)
            await self._ws_out(registry, label)
        except ValueError:
            pass

    async def connect(self):
        self.session_id = normalize_session_id(
            self.scope["url_route"]["kwargs"]["session_id"]
        )
        scraper_debug("ws:connect_start", self.session_id)
        await self.accept()
        scraper_debug("ws:connect_accepted", self.session_id)

        await self._get_or_create_session()
        await self._ws_out(make_ready_message(self.session_id), "ready")
        await self._send_page_context("page_context_on_connect")
        scraper_debug("ws:connect_complete", self.session_id)

    async def disconnect(self, close_code):
        scraper_debug("ws:disconnect", self.session_id, close_code=close_code)

    async def receive_json(self, content, **kwargs):
        message = normalize_inbound_message(content)
        action = message.get("action")
        if action != "ping":
            scraper_debug("ws:recv", self.session_id, action=action or "(none)")
        try:
            if action in ("load_url", "open_url"):
                await self._handle_load_url(message)
            elif action == "ping":
                if not await session_touch(self.session_id):
                    await self._ws_out({
                        "type": WS_MSG_ERROR,
                        "message": "Scraper session not found.",
                    }, "ping_error")
            elif action == "highlight":
                target_id = (message.get("target_id") or "").strip() or None
                entry = normalize_selector_payload(message.get("selector"))
                await session_highlight(
                    self.session_id,
                    entry or None,
                    target_id=target_id,
                )
            elif action == "test_selector":
                entry = normalize_selector_payload(message.get("selector"))
                if not entry:
                    raise ValueError("selector is required.")
                result = await session_test_selector(self.session_id, entry)
                await self._ws_out(result, "selector_test")
            elif action == "get_page_context":
                await self._send_page_context("get_page_context")
            elif action == "get_element_registry":
                await self._send_element_registry("get_element_registry")
            elif action == "resolve_element":
                target_id = _target_id_from_message(message)
                result = await session_resolve_element(self.session_id, target_id)
                await self._ws_out(result, "resolve_element")
            elif action == "select_element":
                target_id = _target_id_from_message(message)
                result = await session_select_element(self.session_id, target_id)
                await self._ws_out(result, "select_element")
            elif action == "click":
                target_id = _target_id_from_message(message)
                result = await session_execute_action(
                    self.session_id, "click", target_id
                )
                await self._ws_out(result, "click")
                await self._send_element_registry("registry_after_click")
            elif action == "extract":
                target_id = _target_id_from_message(message)
                result = await session_execute_action(
                    self.session_id, "extract", target_id
                )
                await self._ws_out(result, "extract")
            elif action == "type":
                target_id = _target_id_from_message(message)
                value = message.get("value") or ""
                result = await session_execute_action(
                    self.session_id,
                    "type",
                    target_id,
                    value=str(value),
                )
                await self._ws_out(result, "type")
            elif action in (
                "picker_enable",
                "picker_disable",
                "hover_point",
                "pick_at_point",
                "stream_start",
                "stream_stop",
            ):
                await self._ws_out({
                    "type": WS_MSG_ERROR,
                    "message": (
                        f"Action '{action}' is deprecated. Use element_registry "
                        "and target_id actions (click, extract, select_element)."
                    ),
                }, "deprecated_action")
            elif action == "close":
                await session_destroy(self.session_id)
                await self.close()
            else:
                await self._ws_out({
                    "type": WS_MSG_ERROR,
                    "message": f"Unknown action: {action}",
                }, "error")
        except ValueError as exc:
            await self._ws_out({"type": WS_MSG_ERROR, "message": str(exc)}, "error")
        except Exception as exc:
            logger.exception("Scraper WebSocket error")
            await self._ws_out({"type": WS_MSG_ERROR, "message": str(exc)}, "error")

    async def _handle_load_url(self, content: dict) -> None:
        url = (content.get("url") or "").strip()
        if not url:
            raise ValueError("url is required.")

        await self._ws_out(
            make_status_message("Loading page…", phase="loading"),
            "status_loading",
        )
        session = await session_open_url(self.session_id, url)

        await self._ws_out({
            "type": WS_MSG_URL_CHANGED,
            "url": session.page.url,
        }, "url_changed")
        await self._ws_out(
            make_status_message("Page loaded", phase="loaded"),
            "status_loaded",
        )
        await self._ws_out(make_ready_message(self.session_id), "ready_after_load")
        await self._send_page_context("page_context_after_load")
        await self._send_element_registry("element_registry_after_load")
        scraper_debug("load_url:COMPLETE", self.session_id, elements=len(session.registry_elements))
