"""
WebSocket consumers for workflow run progress.

- Per-run:   ws://host/ws/workflow/run/<run_id>/
- Per-workflow (manual + schedule): ws://host/ws/workflow/<workflow_id>/live/
"""
from __future__ import annotations

import logging

from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncJsonWebsocketConsumer

from node_editor.models import Workflow, WorkflowRun
from node_editor.run_workflow import WS_ERROR, WS_READY, workflow_run_group_name
from node_editor.run_workflow.events import workflow_live_group_name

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
            "triggered_by": run.triggered_by,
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


class WorkflowLiveConsumer(AsyncJsonWebsocketConsumer):
    """
    Editor-scoped feed for every run of a workflow (including Schedule).

    Clients stay connected while the canvas is open and refresh node data when
    scheduled runs finish — without requiring the transport Play button.
    """

    workflow_id: int
    group_name: str

    @database_sync_to_async
    def _workflow_exists(self) -> bool:
        return Workflow.objects.filter(pk=self.workflow_id).exists()

    @database_sync_to_async
    def _latest_run_snapshot(self) -> dict | None:
        run = (
            WorkflowRun.objects.filter(workflow_id=self.workflow_id)
            .order_by("-created")
            .first()
        )
        if run is None:
            return None
        return {
            "run_id": run.id,
            "status": run.status,
            "triggered_by": run.triggered_by,
            "current_node_html_id": run.current_node_html_id or "",
        }

    async def connect(self):
        raw_id = self.scope["url_route"]["kwargs"]["workflow_id"]
        try:
            self.workflow_id = int(raw_id)
        except (TypeError, ValueError):
            await self.close(code=4000)
            return

        if not await self._workflow_exists():
            await self.close(code=4004)
            return

        self.group_name = workflow_live_group_name(self.workflow_id)
        await self.channel_layer.group_add(self.group_name, self.channel_name)
        await self.accept()

        latest = await self._latest_run_snapshot()
        await self.send_json({
            "type": WS_READY,
            "workflow_id": self.workflow_id,
            "latest_run": latest,
        })

    async def disconnect(self, close_code):
        if hasattr(self, "group_name"):
            await self.channel_layer.group_discard(self.group_name, self.channel_name)

    async def receive_json(self, content, **kwargs):
        action = (content or {}).get("action", "")
        if action == "ping":
            await self.send_json({"type": "pong", "workflow_id": self.workflow_id})
            return
        await self.send_json({
            "type": WS_ERROR,
            "workflow_id": self.workflow_id,
            "message": f"Unknown action: {action or '(empty)'}",
        })

    async def run_event(self, event):
        await self.send_json({
            "type": event["event"],
            "run_id": event["run_id"],
            "workflow_id": event.get("workflow_id") or self.workflow_id,
            "payload": event.get("payload") or {},
        })
