"""
WebSocket consumer for live workflow run progress.

Frontend contract:
  ws://host/ws/workflow/run/<run_id>/

  Inbound actions:
    ping
    pause

  Outbound types:
    ready, run_started, node_started, node_done, node_failed, node_skipped,
    run_paused, run_completed, error
"""
from __future__ import annotations

import logging

from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncJsonWebsocketConsumer

from node_editor.models import WorkflowRun
from node_editor.workflow_events import WS_ERROR, WS_READY, workflow_run_group_name

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = frozenset({"success", "failed", "partial"})


class WorkflowRunConsumer(AsyncJsonWebsocketConsumer):
    run_id: int
    group_name: str

    @database_sync_to_async
    def _get_run(self) -> WorkflowRun | None:
        return WorkflowRun.objects.filter(pk=self.run_id).select_related("workflow").first()

    @database_sync_to_async
    def _request_pause(self) -> tuple[bool, str]:
        run = WorkflowRun.objects.filter(pk=self.run_id).first()
        if run is None:
            return False, "Workflow run not found."
        if run.status in TERMINAL_STATUSES:
            return False, f"Run already finished with status '{run.status}'."
        if run.status == "paused":
            return False, "Run is already paused."
        run.pause_requested = True
        run.save(update_fields=["pause_requested"])
        return True, ""

    async def connect(self):
        raw_id = self.scope["url_route"]["kwargs"]["run_id"]
        try:
            self.run_id = int(raw_id)
        except (TypeError, ValueError):
            await self.close(code=4000)
            return

        run = await self._get_run()
        if run is None:
            await self.close(code=4004)
            return

        self.group_name = workflow_run_group_name(self.run_id)
        await self.channel_layer.group_add(self.group_name, self.channel_name)
        await self.accept()

        await self.send_json({
            "type": WS_READY,
            "run_id": self.run_id,
            "workflow_id": run.workflow_id,
            "status": run.status,
            "node_logs": run.node_logs or [],
            "current_node_html_id": run.current_node_html_id or "",
        })

    async def disconnect(self, close_code):
        if hasattr(self, "group_name"):
            await self.channel_layer.group_discard(self.group_name, self.channel_name)

    async def receive_json(self, content, **kwargs):
        action = (content or {}).get("action", "")
        if action == "ping":
            await self.send_json({"type": "pong", "run_id": self.run_id})
            return
        if action == "pause":
            ok, message = await self._request_pause()
            if not ok:
                await self.send_json({
                    "type": WS_ERROR,
                    "run_id": self.run_id,
                    "message": message,
                })
            return
        await self.send_json({
            "type": WS_ERROR,
            "run_id": self.run_id,
            "message": f"Unknown action: {action or '(empty)'}",
        })

    async def run_event(self, event):
        await self.send_json({
            "type": event["event"],
            "run_id": event["run_id"],
            "workflow_id": event.get("workflow_id"),
            "payload": event.get("payload") or {},
        })
