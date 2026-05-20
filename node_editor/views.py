import logging
import os
import time
import uuid
from pathlib import Path
from urllib import request as urllib_request

from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.views import APIView

from node_editor.utils.miscellaneous.scraper import normalize_session_id, session_destroy

from .models import NodeCategory, Node, Workflow, NodeItem, Connection
from .serializers import (
    NodeCategorySerializer,
    NodeSerializer,
    WorkflowSerializer,
    NodeItemSerializer,
    ConnectionSerializer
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
