import logging
import os
import time
import uuid
from pathlib import Path
from urllib import request as urllib_request

from rest_framework import generics, status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from node_editor.utils.miscellaneous.scraper import normalize_session_id, session_destroy

from .models import NodeCategory, Node, Workflow, NodeItem, Connection, WorkflowRun
from .serializers import (
    NodeCategorySerializer,
    NodeSerializer,
    WorkflowSerializer,
    NodeItemSerializer,
    ConnectionSerializer,
    WorkflowRunSerializer,
)

from .dispatcher import get_reader_function

logger = logging.getLogger(__name__)


class NodeCategoryListCreate(generics.ListCreateAPIView):
    queryset = NodeCategory.objects.all()
    serializer_class = NodeCategorySerializer


class NodeCategoryDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = NodeCategory.objects.all()
    serializer_class = NodeCategorySerializer


class NodeListCreate(generics.ListCreateAPIView):
    queryset = Node.objects.all()
    serializer_class = NodeSerializer


class NodeDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = Node.objects.all()
    serializer_class = NodeSerializer


class WorkflowListCreate(generics.ListCreateAPIView):
    queryset = Workflow.objects.all()
    serializer_class = WorkflowSerializer


class WorkflowDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = Workflow.objects.all()
    serializer_class = WorkflowSerializer


class WorkflowBulkDelete(generics.GenericAPIView):
    queryset = Workflow.objects.all()

    def post(self, request):
        ids = request.data
        for workflow_id in ids:
            workflow = Workflow.objects.get(id=workflow_id)
            workflow.delete()
        return Workflow(ids, status=status.HTTP_200_OK)


class NodeItemListCreate(generics.ListCreateAPIView):
    queryset = NodeItem.objects.all()
    serializer_class = NodeItemSerializer


class NodeItemDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = NodeItem.objects.all()
    serializer_class = NodeItemSerializer


class NodeItemUpdateFormData(generics.RetrieveUpdateAPIView):
    queryset = NodeItem.objects.all()
    serializer_class = NodeItemSerializer

    def update(self, request, *args, **kwargs):
        partial = kwargs.pop("partial", False)
        instance = self.get_object()
        request_data = request.data.copy()

        # Safely access the formData from request
        form_data = request_data.get('formData', {}) or {}
        form_data['node_item_id'] = form_data.get('node_item_id') or instance.id
        request_data['formData'] = form_data
        # Parent is set from Connection signals only; clients often send parent: null
        # with the full node payload, which would clear the FK and break readers on the next save.
        request_data.pop('parent', None)
        original_id = instance.original_id
        is_bar_chart = original_id == "bar_chart"
        t0 = time.monotonic() if is_bar_chart else None

        def _bar_chart_view_log(msg: str) -> None:
            logger.info(msg)
            print(msg, flush=True)

        if is_bar_chart:
            fd = form_data if isinstance(form_data, dict) else {}
            _bar_chart_view_log(
                "[BAR_CHART] PUT form_data start | pk=%s node_item_id=%s x=%s y=%s theme=%s"
                % (
                    kwargs.get("pk"),
                    fd.get("node_item_id"),
                    fd.get("x_column") or fd.get("xColumn"),
                    fd.get("y_column") or fd.get("yColumn"),
                    fd.get("theme"),
                )
            )

        # Get the appropriate reader function using the dispatcher
        reader_function = get_reader_function(original_id)

        # Execute the function if found, otherwise return empty dict
        try:
            response_data = reader_function(form_data) if reader_function else {}
        except Exception:
            if is_bar_chart:
                logger.exception(
                    "[BAR_CHART] reader raised | pk=%s elapsed_ms=%s",
                    kwargs.get("pk"),
                    int((time.monotonic() - t0) * 1000),
                )
            raise

        if is_bar_chart:
            fig = (response_data or {}).get("plotly_figure")
            trace_count = (
                len(fig.get("data", [])) if isinstance(fig, dict) else 0
            )
            _bar_chart_view_log(
                "[BAR_CHART] reader returned | pk=%s elapsed_ms=%s "
                "has_figure=%s traces=%s message=%s"
                % (
                    kwargs.get("pk"),
                    int((time.monotonic() - t0) * 1000),
                    trace_count > 0,
                    trace_count,
                    (response_data or {}).get("message")
                    or (response_data or {}).get("error"),
                )
            )

        # Update the instance and save
        request_data["response_data"] = response_data
        instance.response_data = response_data
        instance.save()

        if is_bar_chart:
            _bar_chart_view_log(
                "[BAR_CHART] instance saved | pk=%s elapsed_ms=%s"
                % (kwargs.get("pk"), int((time.monotonic() - t0) * 1000))
            )

        # Proceed with the normal update flow
        serializer = self.get_serializer(instance, data=request_data, partial=partial)
        serializer.is_valid(raise_exception=True)
        self.perform_update(serializer)

        if is_bar_chart:
            rd = serializer.data.get("response_data") or {}
            fig = rd.get("plotly_figure")
            trace_count = (
                len(fig.get("data", [])) if isinstance(fig, dict) else 0
            )
            _bar_chart_view_log(
                "[BAR_CHART] HTTP response ready | pk=%s elapsed_ms=%s "
                "has_figure=%s traces=%s"
                % (
                    kwargs.get("pk"),
                    int((time.monotonic() - t0) * 1000),
                    trace_count > 0,
                    trace_count,
                )
            )

        return Response(serializer.data)


class ConnectionListCreate(generics.ListCreateAPIView):
    queryset = Connection.objects.all()
    serializer_class = ConnectionSerializer


class ConnectionNodeDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = Connection.objects.all()
    serializer_class = ConnectionSerializer


class ScraperSessionListCreate(APIView):
    """
    POST /node_editor/scraper/session/
    Body: {"url": "https://...", "node_item_id": 123}
    Response: {"session_id": "<str>", "url": "https://..."}
    """

    def post(self, request):
        url = (request.data.get("url") or "").strip()
        node_item_id = request.data.get("node_item_id")

        if node_item_id is not None:
            if not NodeItem.objects.filter(pk=node_item_id).exists():
                return Response(
                    {"detail": f"NodeItem {node_item_id} does not exist."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

        session_id = normalize_session_id(request.data.get("session_id") or uuid.uuid4())

        # Reserve session id only — Playwright starts on WebSocket connect (same event loop).
        # Creating the browser here via async_to_sync breaks the live session under Daphne.
        return Response(
            {
                "session_id": session_id,
                "id": session_id,
                "url": url,
            },
            status=status.HTTP_201_CREATED,
        )


class ScraperSessionDetail(APIView):
    """DELETE /node_editor/scraper/session/<session_id>/"""

    def delete(self, request, session_id):
        from asgiref.sync import async_to_sync

        async_to_sync(session_destroy)(session_id)
        return Response(status=status.HTTP_204_NO_CONTENT)


class DownloadFile(APIView):

    def post(self, request):
        base_dir = Path(__file__).resolve().parent
        node_item = request.data
        filename = node_item['filename']
        filepath = os.path.join(base_dir, "utils", "files", filename)
        p = Path(filepath)
        urllib_request.urlretrieve(p.as_uri(), filename)
        return Response(status=status.HTTP_204_NO_CONTENT)


def _build_ws_url(request, run_id: int) -> str:
    scheme = "wss" if request.is_secure() else "ws"
    return f"{scheme}://{request.get_host()}/ws/workflow/run/{run_id}/"


_TERMINAL_RUN_STATUSES = frozenset({"success", "failed", "partial"})


class WorkflowAssistant(APIView):
    """
    POST /node_editor/<workflow_id>/assistant/
    Body: { "prompt": "...", "document_ids": [1], "mode": "start"|"help" }
    """

    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        from node_editor.utils.miscellaneous.ai_assistant import (
            AssistantGeminiError,
            AssistantValidationError,
            run_assistant,
        )

        workflow = Workflow.objects.filter(pk=pk).first()
        if workflow is None:
            return Response({"detail": "Workflow not found."}, status=status.HTTP_404_NOT_FOUND)

        prompt = request.data.get("prompt", "")
        mode = request.data.get("mode", "start")
        raw_ids = request.data.get("document_ids") or []
        try:
            document_ids = [int(x) for x in raw_ids]
        except (TypeError, ValueError):
            return Response(
                {"detail": "document_ids must be a list of integers."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            result = run_assistant(
                workflow,
                request.user,
                prompt=prompt,
                document_ids=document_ids,
                mode=mode,
            )
        except AssistantValidationError as exc:
            return Response({"detail": str(exc)}, status=exc.status_code)
        except AssistantGeminiError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_502_BAD_GATEWAY)

        node_items = NodeItemSerializer(
            result.pop("node_items"),
            many=True,
            context={"request": request},
        ).data
        connections = ConnectionSerializer(
            result.pop("connections"),
            many=True,
            context={"request": request},
        ).data

        payload = {
            **result,
            "workflow_id": workflow.id,
            "node_items": node_items,
            "connections": connections,
        }
        http_status = status.HTTP_201_CREATED if mode == "start" else status.HTTP_200_OK
        return Response(payload, status=http_status)


class PythonCodeGenerate(APIView):
    """
    POST /node_editor/node_item/<node_item_id>/generate_python/
    Body: { "prompt": "...", "context": { "rows": 10, "columns": 3, "column_names": [] } }
    """

    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        from node_editor.utils.miscellaneous.python_code_ai import (
            PythonCodeAiError,
            PythonCodeGeminiError,
            run_python_code_generate,
        )

        node_item = NodeItem.objects.select_related("workflow").filter(pk=pk).first()
        if node_item is None:
            return Response({"detail": "Node item not found."}, status=status.HTTP_404_NOT_FOUND)
        if node_item.workflow.user_id != request.user.id:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        user_prompt = request.data.get("prompt", "")
        context = request.data.get("context") or {}
        if not isinstance(context, dict):
            return Response(
                {"detail": "context must be an object."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            result = run_python_code_generate(
                node_item,
                user_prompt=user_prompt,
                context=context,
            )
        except PythonCodeAiError as exc:
            return Response({"detail": str(exc)}, status=exc.status_code)
        except PythonCodeGeminiError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_502_BAD_GATEWAY)

        return Response(result, status=status.HTTP_200_OK)


class WorkflowRunStart(APIView):
    """
    POST /node_editor/<workflow_id>/run/
    Body (optional): {"start_node_html_id": "...", "on_failure": "stop"|"continue"}
    """

    def post(self, request, pk):
        workflow = Workflow.objects.filter(pk=pk).first()
        if workflow is None:
            return Response({"detail": "Workflow not found."}, status=status.HTTP_404_NOT_FOUND)

        start_node_html_id = (request.data.get("start_node_html_id") or "").strip() or None
        on_failure = request.data.get("on_failure") or "stop"
        if on_failure not in ("stop", "continue"):
            return Response(
                {"detail": "on_failure must be 'stop' or 'continue'."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        workflow_run = WorkflowRun.objects.create(
            workflow=workflow,
            triggered_by="manual",
            status="pending",
        )

        from node_editor.tasks import run_workflow_task

        run_workflow_task.delay(
            workflow.id,
            None,
            "manual",
            workflow_run_id=workflow_run.id,
            start_node_html_id=start_node_html_id,
            on_failure=on_failure,
        )

        return Response(
            {
                "run_id": workflow_run.id,
                "workflow_id": workflow.id,
                "status": workflow_run.status,
                "ws_url": _build_ws_url(request, workflow_run.id),
            },
            status=status.HTTP_202_ACCEPTED,
        )


class WorkflowRunList(APIView):
    """GET /node_editor/<workflow_id>/runs/"""

    def get(self, request, pk):
        if not Workflow.objects.filter(pk=pk).exists():
            return Response({"detail": "Workflow not found."}, status=status.HTTP_404_NOT_FOUND)
        runs = WorkflowRun.objects.filter(workflow_id=pk).order_by("-created")[:50]
        serializer = WorkflowRunSerializer(runs, many=True, context={"request": request})
        return Response(serializer.data)


class WorkflowRunDetail(APIView):
    """GET /node_editor/runs/<run_id>/ — poll fallback when WebSocket disconnects."""

    def get(self, request, run_id):
        workflow_run = WorkflowRun.objects.filter(pk=run_id).select_related("workflow").first()
        if workflow_run is None:
            return Response({"detail": "Workflow run not found."}, status=status.HTTP_404_NOT_FOUND)
        data = WorkflowRunSerializer(workflow_run, context={"request": request}).data
        data["ws_url"] = _build_ws_url(request, workflow_run.id)
        return Response(data)


class WorkflowRunPause(APIView):
    """POST /node_editor/runs/<run_id>/pause/"""

    def post(self, request, run_id):
        workflow_run = WorkflowRun.objects.filter(pk=run_id).first()
        if workflow_run is None:
            return Response({"detail": "Workflow run not found."}, status=status.HTTP_404_NOT_FOUND)
        if workflow_run.status in _TERMINAL_RUN_STATUSES:
            return Response(
                {"detail": f"Run already finished with status '{workflow_run.status}'."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if workflow_run.status == "paused":
            return Response(
                {"run_id": workflow_run.id, "status": "paused", "message": "Already paused."},
                status=status.HTTP_200_OK,
            )
        workflow_run.pause_requested = True
        workflow_run.save(update_fields=["pause_requested"])
        return Response(
            {
                "run_id": workflow_run.id,
                "status": workflow_run.status,
                "pause_requested": True,
                "message": "Pause requested; takes effect before the next node.",
            },
            status=status.HTTP_200_OK,
        )


class WorkflowRunResume(APIView):
    """POST /node_editor/runs/<run_id>/resume/"""

    def post(self, request, run_id):
        workflow_run = WorkflowRun.objects.filter(pk=run_id).first()
        if workflow_run is None:
            return Response({"detail": "Workflow run not found."}, status=status.HTTP_404_NOT_FOUND)
        if workflow_run.status != "paused":
            return Response(
                {"detail": f"Cannot resume run with status '{workflow_run.status}'. Only paused runs can be resumed."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        on_failure = request.data.get("on_failure") or "stop"
        if on_failure not in ("stop", "continue"):
            return Response(
                {"detail": "on_failure must be 'stop' or 'continue'."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        workflow_run.pause_requested = False
        workflow_run.status = "pending"
        workflow_run.save(update_fields=["pause_requested", "status"])

        from node_editor.tasks import run_workflow_task

        run_workflow_task.delay(
            workflow_run.workflow_id,
            None,
            workflow_run.triggered_by,
            workflow_run_id=workflow_run.id,
            on_failure=on_failure,
        )

        return Response(
            {
                "run_id": workflow_run.id,
                "workflow_id": workflow_run.workflow_id,
                "status": "pending",
                "current_node_html_id": workflow_run.current_node_html_id,
                "ws_url": _build_ws_url(request, workflow_run.id),
                "message": "Resume enqueued.",
            },
            status=status.HTTP_202_ACCEPTED,
        )
