import logging
import os
from pathlib import Path
from urllib import request as urllib_request

from django.db import transaction
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import extend_schema
from rest_framework import generics, status
from rest_framework.exceptions import NotFound, ValidationError
from rest_framework.permissions import IsAuthenticated, IsAuthenticatedOrReadOnly
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import NodeCategory, Node, Workflow, NodeItem, Connection, WorkflowRun
from .serializers import (
    NodeCategorySerializer,
    NodeSerializer,
    WorkflowSerializer,
    NodeItemSerializer,
    ConnectionSerializer,
    WorkflowRunSerializer,
    WorkflowRunDetailSerializer,
    WorkflowBulkDeleteRequestSerializer,
    WorkflowBulkDeleteResponseSerializer,
    WorkflowRunStartRequestSerializer,
    WorkflowRunStartResponseSerializer,
    WorkflowRunPauseResponseSerializer,
    WorkflowRunResumeRequestSerializer,
    WorkflowRunResumeResponseSerializer,
    WorkflowAssistantRequestSerializer,
    PythonCodeGenerateRequestSerializer,
    PythonCodeGenerateResponseSerializer,
    DownloadFileRequestSerializer,
    ReadSqlListTablesRequestSerializer,
)

from .dispatcher import get_reader_function
from .run_log import log_workflow_activity
from node_editor.utils.visualization.form_data_hooks import form_data_update_context

logger = logging.getLogger(__name__)

_TERMINAL_RUN_STATUSES = frozenset({"success", "failed", "partial"})


def _request_context(request):
    return {"request": request}


def get_workflow(pk):
    workflow = Workflow.objects.filter(pk=pk).first()
    if workflow is None:
        raise NotFound("Workflow not found.")
    return workflow


def get_workflow_run(run_id, *, select_related=None):
    qs = WorkflowRun.objects.filter(pk=run_id)
    if select_related:
        qs = qs.select_related(select_related)
    workflow_run = qs.first()
    if workflow_run is None:
        raise NotFound("Workflow run not found.")
    return workflow_run


def ensure_workflow_owner(request, workflow):
    if workflow.user_id != request.user.id:
        raise NotFound("Workflow not found.")


def ensure_workflow_run_owner(request, workflow_run):
    if workflow_run.workflow.user_id != request.user.id:
        raise NotFound("Workflow run not found.")


def ensure_run_not_terminal(workflow_run):
    if workflow_run.status in _TERMINAL_RUN_STATUSES:
        raise ValidationError(
            f"Run already finished with status '{workflow_run.status}'."
        )


def ensure_run_paused(workflow_run):
    if workflow_run.status != "paused":
        raise ValidationError(
            f"Cannot resume run with status '{workflow_run.status}'. "
            "Only paused runs can be resumed."
        )


def parse_on_failure(value):
    on_failure = value or "stop"
    if on_failure not in ("stop", "continue"):
        raise ValidationError("on_failure must be 'stop' or 'continue'.")
    return on_failure


# The node catalog is the same for every user and backs the public Documentation
# page (/documentation#node-reference/...), so reads stay open to anonymous
# visitors. Writes still require a session — the catalog is maintained through
# Wagtail admin (see wagtail_hooks.py), never by the web client.
class NodeCategoryListCreate(generics.ListCreateAPIView):
    queryset = NodeCategory.objects.all()
    serializer_class = NodeCategorySerializer
    permission_classes = [IsAuthenticatedOrReadOnly]


class NodeCategoryDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = NodeCategory.objects.all()
    serializer_class = NodeCategorySerializer
    permission_classes = [IsAuthenticatedOrReadOnly]


class NodeListCreate(generics.ListCreateAPIView):
    queryset = Node.objects.all()
    serializer_class = NodeSerializer
    permission_classes = [IsAuthenticatedOrReadOnly]


class NodeDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = Node.objects.all()
    serializer_class = NodeSerializer
    permission_classes = [IsAuthenticatedOrReadOnly]


class WorkflowListCreate(generics.ListCreateAPIView):
    queryset = Workflow.objects.all()
    serializer_class = WorkflowSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Workflow.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        workflow = serializer.save()
        log_workflow_activity("workflow_created", workflow=workflow, request=self.request)


class WorkflowDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = Workflow.objects.all()
    serializer_class = WorkflowSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Workflow.objects.filter(user=self.request.user)

    def perform_update(self, serializer):
        previous_name = serializer.instance.name
        workflow = serializer.save()
        log_workflow_activity(
            "workflow_updated",
            workflow=workflow,
            request=self.request,
            # A rename is the edit worth spotting in an audit trail — it is how
            # "Customer Import" in yesterday's run logs stops matching anything.
            renamed_from=previous_name if previous_name != workflow.name else None,
        )

    def perform_destroy(self, instance):
        workflow_id, workflow_name = instance.id, instance.name
        instance.delete()
        log_workflow_activity(
            "workflow_deleted",
            workflow_id=workflow_id,
            workflow_name=workflow_name,
            request=self.request,
        )


class WorkflowBulkDelete(generics.GenericAPIView):
    """Bulk-delete workflows. Same auth posture as WorkflowDetail."""

    queryset = Workflow.objects.all()
    permission_classes = [IsAuthenticated]

    @extend_schema(
        request=WorkflowBulkDeleteRequestSerializer,
        responses=WorkflowBulkDeleteResponseSerializer,
    )
    def post(self, request):
        """
        Accept either a raw JSON list of ids, or {"ids": [...]}.
        """
        payload = request.data
        if isinstance(payload, dict):
            ids = payload.get("ids", payload.get("id_list"))
        else:
            ids = payload

        if not isinstance(ids, (list, tuple)):
            raise ValidationError(
                "Expected a list of workflow ids, or an object with an 'ids' list."
            )

        cleaned_ids = []
        for raw in ids:
            try:
                cleaned_ids.append(int(raw))
            except (TypeError, ValueError) as exc:
                raise ValidationError("All ids must be integers.") from exc

        if not cleaned_ids:
            return Response({"deleted": []}, status=status.HTTP_200_OK)

        workflows = list(Workflow.objects.filter(id__in=cleaned_ids, user=request.user))
        deleted_ids = [workflow.id for workflow in workflows]
        deleted_names = {workflow.id: workflow.name for workflow in workflows}

        with transaction.atomic():
            for workflow in workflows:
                workflow.delete()

        # After the transaction commits, so the audit trail never claims a
        # deletion that rolled back.
        for workflow_id in deleted_ids:
            log_workflow_activity(
                "workflow_deleted",
                workflow_id=workflow_id,
                workflow_name=deleted_names[workflow_id],
                request=request,
                bulk=True,
            )

        return Response({"deleted": deleted_ids}, status=status.HTTP_200_OK)


class NodeItemListCreate(generics.ListCreateAPIView):
    queryset = NodeItem.objects.all()
    serializer_class = NodeItemSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return NodeItem.objects.filter(workflow__user=self.request.user)


class NodeItemDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = NodeItem.objects.all()
    serializer_class = NodeItemSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return NodeItem.objects.filter(workflow__user=self.request.user)


class NodeItemUpdateFormData(generics.RetrieveUpdateAPIView):
    queryset = NodeItem.objects.all()
    serializer_class = NodeItemSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return NodeItem.objects.filter(workflow__user=self.request.user)

    @staticmethod
    def _record_node_usage(user, instance, usage):
        """Bill a node's LLM call. Never breaks the node over a metering failure."""
        if not isinstance(usage, dict) or not usage.get("total_tokens"):
            return
        try:
            from pricing.models import UsageRecord

            UsageRecord.objects.create(
                user=user,
                workflow=instance.workflow,
                kind=UsageRecord.Kind.REPORT
                if instance.original_id == "report"
                else UsageRecord.Kind.AI_ASSISTANT,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                model_name=usage.get("model_name", ""),
            )
        except Exception:
            logger.exception(
                "Failed to record node LLM usage node_item_id=%s", getattr(instance, "id", None)
            )

    def update(self, request, *args, **kwargs):
        partial = kwargs.pop("partial", False)
        instance = self.get_object()
        request_data = request.data.copy()

        from pricing.entitlements import assert_node_allowed

        assert_node_allowed(request.user, instance.original_id)

        # Safely access the formData from request
        form_data = request_data.get('formData', {}) or {}
        form_data['node_item_id'] = form_data.get('node_item_id') or instance.id
        request_data['formData'] = form_data
        # Parent is set from Connection signals only; clients often send parent: null
        # with the full node payload, which would clear the FK and break readers on the next save.
        request_data.pop('parent', None)
        original_id = instance.original_id
        update_ctx = form_data_update_context(
            original_id,
            pk=kwargs.get("pk"),
            form_data=form_data,
        )

        # Get the appropriate reader function using the dispatcher
        reader_function = get_reader_function(original_id)

        # Execute the function if found, otherwise return empty dict
        try:
            reader_result = reader_function(form_data) if reader_function else {}
        except Exception:
            update_ctx.reader_failed()
            raise

        # A node that called an LLM reports its token spend on `_usage`. Meter it
        # against the same UsageRecord ledger the AI Assistant endpoint writes to,
        # and strip it before the payload is stored — it is billing data, not part
        # of the node's output.
        if isinstance(reader_result, dict) and reader_result.get('_usage'):
            self._record_node_usage(request.user, instance, reader_result.pop('_usage'))

        if isinstance(reader_result, dict) and reader_result.get('preserve_previous_output'):
            preserved = {
                k: v for k, v in reader_result.items()
                if k != 'preserve_previous_output'
            }
            response_data = dict(instance.response_data or {})
            response_data.update(preserved)
        else:
            response_data = reader_result or {}

        update_ctx.reader_success(response_data or {})

        # Update the instance and save
        request_data["response_data"] = response_data
        instance.response_data = response_data
        instance.save()

        update_ctx.instance_saved()

        # Proceed with the normal update flow
        serializer = self.get_serializer(instance, data=request_data, partial=partial)
        serializer.is_valid(raise_exception=True)
        self.perform_update(serializer)

        update_ctx.response_ready(serializer.data)

        return Response(serializer.data)


class NodeItemDuplicate(APIView):
    permission_classes = [IsAuthenticated]

    @extend_schema(request=None, responses=NodeItemSerializer)
    def post(self, request, pk):
        try:
            source = NodeItem.objects.select_related('workflow').get(pk=pk)
        except NodeItem.DoesNotExist:
            return Response({'detail': 'Node item not found.'}, status=status.HTTP_404_NOT_FOUND)

        if source.workflow.user_id != request.user.id:
            return Response({'detail': 'Node item not found.'}, status=status.HTTP_404_NOT_FOUND)

        from pricing.entitlements import assert_node_allowed

        assert_node_allowed(request.user, source.original_id)

        from node_editor.utils.node_item_duplicate import duplicate_node_item

        duplicate = duplicate_node_item(source)
        serializer = NodeItemSerializer(duplicate, context=_request_context(request))
        return Response(serializer.data, status=status.HTTP_201_CREATED)


class ConnectionListCreate(generics.ListCreateAPIView):
    queryset = Connection.objects.all()
    serializer_class = ConnectionSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Connection.objects.filter(workflow__user=self.request.user)


class ConnectionNodeDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = Connection.objects.all()
    serializer_class = ConnectionSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Connection.objects.filter(workflow__user=self.request.user)


class DownloadFile(APIView):

    @extend_schema(request=DownloadFileRequestSerializer, responses={204: None})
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


class WorkflowAssistant(APIView):
    """
    GET/POST/DELETE /node_editor/<workflow_id>/assistant/

    GET    — load the last saved prompt / attached file / result (or empty)
    POST   — run the assistant (body: prompt, document_ids) and persist the
             prompt + primary file_id + result onto the hidden ai_assistant NodeItem
    DELETE — clear the stored prompt/file_id/result on the hidden NodeItem

    Pro plan only (same gate as the AI prompt in the node library).
    """

    permission_classes = [IsAuthenticated]

    def _owned_workflow(self, request, pk):
        from pricing.entitlements import assert_ai_assistant_allowed

        assert_ai_assistant_allowed(request.user)
        workflow = get_workflow(pk)
        if workflow.user_id != request.user.id:
            return None
        return workflow

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def get(self, request, pk):
        from node_editor.ai_assistant import get_workflow_ai_assistant_state

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = get_workflow_ai_assistant_state(workflow)
        except Exception as exc:
            logger.exception("Workflow ai_assistant GET failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(payload, status=status.HTTP_200_OK)

    @extend_schema(request=WorkflowAssistantRequestSerializer, responses=OpenApiTypes.OBJECT)
    def post(self, request, pk):
        from node_editor.ai_assistant import (
            AssistantGeminiError,
            AssistantValidationError,
            persist_ai_assistant_run,
            run_assistant,
        )

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        prompt = request.data.get("prompt", "")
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
            )
        except AssistantValidationError as exc:
            return Response({"detail": str(exc)}, status=exc.status_code)
        except AssistantGeminiError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_502_BAD_GATEWAY)

        usage = result.pop("_usage", None)
        if usage and usage.get("total_tokens"):
            from pricing.models import UsageRecord

            UsageRecord.objects.create(
                user=request.user,
                workflow=workflow,
                kind=UsageRecord.Kind.AI_ASSISTANT,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                model_name=usage.get("model_name", ""),
            )

        try:
            ai_node_item_id = persist_ai_assistant_run(
                workflow,
                prompt=prompt,
                file_id=document_ids[0] if document_ids else None,
                result=result,
            )
        except ValueError:
            logger.exception(
                "Workflow ai_assistant persistence failed workflow_id=%s", pk
            )
            ai_node_item_id = None

        ctx = _request_context(request)
        node_items = NodeItemSerializer(
            result.pop("node_items"),
            many=True,
            context=ctx,
        ).data
        # Nodes the assistant reconfigured in place rather than created. They go
        # back as full serialized items so the canvas can swap its copy without
        # a refetch, the same way it does for new ones.
        updated_node_items = NodeItemSerializer(
            result.pop("updated_node_items", []),
            many=True,
            context=ctx,
        ).data
        connections = ConnectionSerializer(
            result.pop("connections"),
            many=True,
            context=ctx,
        ).data

        payload = {
            **result,
            "workflow_id": workflow.id,
            "node_item_id": ai_node_item_id,
            "node_items": node_items,
            "updated_node_items": updated_node_items,
            "connections": connections,
        }
        http_status = (
            status.HTTP_201_CREATED if node_items else status.HTTP_200_OK
        )
        return Response(payload, status=http_status)

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def delete(self, request, pk):
        from node_editor.ai_assistant import clear_workflow_ai_assistant

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = clear_workflow_ai_assistant(workflow)
        except Exception as exc:
            logger.exception("Workflow ai_assistant DELETE failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(payload, status=status.HTTP_200_OK)


class PythonCodeGenerate(APIView):
    """
    POST /node_editor/node_item/<node_item_id>/generate_python/
    Body: { "prompt": "...", "context": { "rows": 10, "columns": 3, "column_names": [] } }
    """

    permission_classes = [IsAuthenticated]

    @extend_schema(
        request=PythonCodeGenerateRequestSerializer,
        responses=PythonCodeGenerateResponseSerializer,
    )
    def post(self, request, pk):
        from node_editor.utils.miscellaneous.python_code.ai import (
            PythonCodeAiError,
            PythonCodeGeminiError,
            generate_python_code,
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

        if node_item.original_id != "python_code":
            return Response(
                {"detail": "AI code generation is only available for Python Code nodes."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            code = generate_python_code(user_prompt=user_prompt, context=context)
        except PythonCodeAiError as exc:
            return Response({"detail": str(exc)}, status=exc.status_code)
        except PythonCodeGeminiError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_502_BAD_GATEWAY)

        return Response({"code": code}, status=status.HTTP_200_OK)


class ReadSqlListTables(APIView):
    """
    POST /node_editor/node_item/<node_item_id>/read_sql/tables/
    Body: { db_type, host, port, database, username, password }

    Lists tables (with columns/types where available) for the Read SQL and
    Write SQL node panels' table pickers — a lightweight probe against the
    connection details currently in the panel, independent of the node's saved
    formData/response_data and of running any query or write. Both nodes share
    the same connection fields and the same list, so they share this endpoint
    (and its original read_sql URL) rather than duplicating it; the write side
    picks an existing table to append to or replace.
    """

    #: original_id values allowed to probe. Anything else has no table picker
    #: and no business handing us database credentials.
    SQL_NODE_IDS = frozenset({"read_sql", "write_sql"})

    permission_classes = [IsAuthenticated]

    @extend_schema(
        request=ReadSqlListTablesRequestSerializer,
        responses=OpenApiTypes.OBJECT,
    )
    def post(self, request, pk):
        from sqlalchemy.exc import SQLAlchemyError

        from node_editor.utils.data.read_sql import list_tables

        node_item = NodeItem.objects.select_related("workflow").filter(pk=pk).first()
        if node_item is None:
            return Response({"detail": "Node item not found."}, status=status.HTTP_404_NOT_FOUND)
        if node_item.workflow.user_id != request.user.id:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)
        if node_item.original_id not in self.SQL_NODE_IDS:
            return Response(
                {"detail": "Table listing is only available for Read SQL and Write SQL nodes."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        from pricing.entitlements import assert_node_allowed

        # Gate on the node actually being probed, not on read_sql — otherwise a
        # plan that disables write_sql would still let its panel connect.
        assert_node_allowed(request.user, node_item.original_id)

        try:
            payload = list_tables(request.data)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except SQLAlchemyError as exc:
            return Response({"detail": f"Connection failed: {exc}"}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as exc:
            logger.exception(
                "SQL list_tables failed node_item_id=%s original_id=%s", pk, node_item.original_id
            )
            return Response({"detail": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        return Response(payload, status=status.HTTP_200_OK)


class WorkflowScheduler(APIView):
    """
    GET/POST/DELETE /node_editor/<workflow_id>/scheduler/

    GET    — load stored schedule (or empty)
    POST   — create or update schedule (body: enabled, schedule_type, …)
    DELETE — clear schedule config on the hidden NodeItem

    Pro plan only (same gate as the scheduler node / transport bar).
    """

    permission_classes = [IsAuthenticated]

    def _owned_workflow(self, request, pk):
        from pricing.entitlements import assert_node_allowed

        assert_node_allowed(request.user, "scheduler")
        workflow = get_workflow(pk)
        if workflow.user_id != request.user.id:
            return None
        return workflow

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def get(self, request, pk):
        from node_editor.scheduler import get_workflow_scheduler_state

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = get_workflow_scheduler_state(workflow)
        except Exception as exc:
            logger.exception("Workflow scheduler GET failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(payload, status=status.HTTP_200_OK)

    @extend_schema(request=OpenApiTypes.OBJECT, responses=OpenApiTypes.OBJECT)
    def post(self, request, pk):
        from node_editor.scheduler import upsert_workflow_schedule

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = upsert_workflow_schedule(workflow, request.data)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as exc:
            logger.exception("Workflow scheduler POST failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        log_workflow_activity(
            "workflow_schedule_changed",
            workflow=workflow,
            request=request,
            enabled=bool(payload.get("enabled")),
            schedule_type=payload.get("schedule_type"),
            interval_seconds=payload.get("interval_seconds"),
            cron=payload.get("cron") or "",
            timezone_name=payload.get("timezone_name"),
            next_run_at=payload.get("next_run_at"),
        )
        return Response(payload, status=status.HTTP_200_OK)

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def delete(self, request, pk):
        from node_editor.scheduler import clear_workflow_schedule

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = clear_workflow_schedule(workflow)
        except Exception as exc:
            logger.exception("Workflow scheduler DELETE failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        log_workflow_activity(
            "workflow_schedule_changed",
            workflow=workflow,
            request=request,
            enabled=False,
            cleared=True,
        )
        return Response(payload, status=status.HTTP_200_OK)


class WorkflowSaveCode(APIView):
    """
    GET/POST/DELETE /node_editor/<workflow_id>/save_code/

    GET    — load stored IR / artifact urls (or empty)
    POST   — export (body: export_format, execute_export, export_name)
    DELETE — remove wf_* documents and clear NodeItem IR

    Pro plan only (same gate as the save_code node / transport bar).
    """

    permission_classes = [IsAuthenticated]

    def _owned_workflow(self, request, pk):
        from pricing.entitlements import assert_node_allowed

        assert_node_allowed(request.user, "save_code")
        workflow = get_workflow(pk)
        if workflow.user_id != request.user.id:
            return None
        return workflow

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def get(self, request, pk):
        from node_editor.save_code import get_workflow_save_code_state

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = get_workflow_save_code_state(workflow)
        except Exception as exc:
            logger.exception("Workflow save_code GET failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(payload, status=status.HTTP_200_OK)

    @extend_schema(request=OpenApiTypes.OBJECT, responses=OpenApiTypes.OBJECT)
    def post(self, request, pk):
        from node_editor.save_code import export_workflow_code

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = export_workflow_code(workflow, request.data)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as exc:
            logger.exception("Workflow save_code failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        return Response(payload, status=status.HTTP_200_OK)

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def delete(self, request, pk):
        from node_editor.save_code import clear_workflow_save_code

        workflow = self._owned_workflow(request, pk)
        if workflow is None:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            payload = clear_workflow_save_code(workflow)
        except Exception as exc:
            logger.exception("Workflow save_code DELETE failed workflow_id=%s", pk)
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(payload, status=status.HTTP_200_OK)


class WorkflowRunStart(APIView):
    """
    POST /node_editor/<workflow_id>/run/
    Body (optional): {"start_node_html_id": "...", "on_failure": "stop"|"continue"}
    """

    permission_classes = [IsAuthenticated]

    @extend_schema(
        request=WorkflowRunStartRequestSerializer,
        responses={202: WorkflowRunStartResponseSerializer},
    )
    def post(self, request, pk):
        workflow = get_workflow(pk)
        ensure_workflow_owner(request, workflow)

        start_node_html_id = (request.data.get("start_node_html_id") or "").strip() or None
        on_failure = parse_on_failure(request.data.get("on_failure"))

        workflow_run = WorkflowRun.objects.create(
            workflow=workflow,
            triggered_by="manual",
            status="pending",
        )

        from node_editor.tasks import run_workflow_task

        run_workflow_task.delay(
            workflow.id,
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

    permission_classes = [IsAuthenticated]

    @extend_schema(responses=WorkflowRunSerializer(many=True))
    def get(self, request, pk):
        workflow = get_workflow(pk)
        ensure_workflow_owner(request, workflow)
        runs = WorkflowRun.objects.filter(workflow_id=pk).order_by("-created")[:50]
        serializer = WorkflowRunSerializer(
            runs, many=True, context=_request_context(request)
        )
        return Response(serializer.data)


class WorkflowRunDetail(APIView):
    """GET /node_editor/runs/<run_id>/ — poll fallback when WebSocket disconnects."""

    permission_classes = [IsAuthenticated]

    @extend_schema(responses=WorkflowRunDetailSerializer)
    def get(self, request, run_id):
        workflow_run = get_workflow_run(run_id, select_related="workflow")
        ensure_workflow_run_owner(request, workflow_run)
        data = WorkflowRunSerializer(
            workflow_run, context=_request_context(request)
        ).data
        data["ws_url"] = _build_ws_url(request, workflow_run.id)
        return Response(data)


class WorkflowRunPause(APIView):
    """POST /node_editor/runs/<run_id>/pause/"""

    permission_classes = [IsAuthenticated]

    @extend_schema(request=None, responses=WorkflowRunPauseResponseSerializer)
    def post(self, request, run_id):
        workflow_run = get_workflow_run(run_id, select_related="workflow")
        ensure_workflow_run_owner(request, workflow_run)
        ensure_run_not_terminal(workflow_run)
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

    permission_classes = [IsAuthenticated]

    @extend_schema(
        request=WorkflowRunResumeRequestSerializer,
        responses={202: WorkflowRunResumeResponseSerializer},
    )
    def post(self, request, run_id):
        workflow_run = get_workflow_run(run_id, select_related="workflow")
        ensure_workflow_run_owner(request, workflow_run)
        ensure_run_paused(workflow_run)

        on_failure = parse_on_failure(request.data.get("on_failure"))

        workflow_run.pause_requested = False
        workflow_run.status = "pending"
        workflow_run.save(update_fields=["pause_requested", "status"])

        from node_editor.tasks import run_workflow_task

        run_workflow_task.delay(
            workflow_run.workflow_id,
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
