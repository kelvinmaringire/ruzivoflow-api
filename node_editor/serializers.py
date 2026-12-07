from rest_framework import serializers
from .models import NodeCategory, Node, Workflow, NodeItem, Connection, WorkflowRun


class NodeCategorySerializer(serializers.ModelSerializer):

    class Meta:
        model = NodeCategory
        fields = '__all__'


class NodeSerializer(serializers.ModelSerializer):
    icon_url = serializers.SerializerMethodField('get_icon_url')
    disabled = serializers.SerializerMethodField('get_disabled')

    class Meta:
        model = Node
        fields = '__all__'

    def get_icon_url(self, obj) -> str | None:
        if obj.icon:
            request = self.context.get('request')
            icon_url = obj.icon.file.url
            return request.build_absolute_uri(icon_url)
        return None

    def get_disabled(self, obj) -> bool:
        from pricing.entitlements import node_disabled_for_user

        request = self.context.get('request')
        user = getattr(request, 'user', None) if request else None
        return node_disabled_for_user(user, obj.html_id)


class WorkflowSerializer(serializers.ModelSerializer):

    class Meta:
        model = Workflow
        fields = '__all__'
        # Ownership always comes from the authenticated request, never a client-submitted
        # value — otherwise any caller could assign a new workflow to another user's id.
        read_only_fields = ['user']

    def create(self, validated_data):
        from pricing.entitlements import assert_can_create_workflow

        request = self.context.get('request')
        user = getattr(request, 'user', None) if request else None
        validated_data['user'] = user
        assert_can_create_workflow(user)
        return super().create(validated_data)


class NodeItemSerializer(serializers.ModelSerializer):
    icon_url = serializers.SerializerMethodField('get_icon_url')

    class Meta:
        model = NodeItem
        fields = '__all__'
        # extra_kwargs = {'node_value': {'write_only': True}}

    def get_icon_url(self, obj) -> str | None:
        if obj.icon:
            request = self.context.get('request')
            icon_url = obj.icon.file.url
            return request.build_absolute_uri(icon_url)
        return None

    def validate(self, attrs):
        """A caller can only attach node items to a workflow they own — otherwise an
        authenticated user could target another user's workflow id directly."""
        workflow = attrs.get('workflow') or getattr(self.instance, 'workflow', None)
        request = self.context.get('request')
        user = getattr(request, 'user', None) if request else None
        if workflow is not None and user is not None and workflow.user_id != user.id:
            raise serializers.ValidationError({'workflow': 'Workflow not found.'})
        return attrs

    def create(self, validated_data):
        from pricing.entitlements import assert_node_allowed
        from node_editor.utils.node_schemas import default_form_data

        request = self.context.get('request')
        user = getattr(request, 'user', None) if request else None
        if user is None or not getattr(user, 'is_authenticated', False):
            workflow = validated_data.get('workflow')
            user = getattr(workflow, 'user', None)
        node = validated_data.get('node')
        original_id = validated_data.get('original_id') or getattr(node, 'html_id', None)
        assert_node_allowed(user, original_id)

        # New nodes land with formData={} from the canvas drop; fill in the
        # schema's known defaults so a node isn't blank until someone opens
        # its panel. Anything the client actually sent (including required
        # fields, which have no schema default) always wins.
        if original_id:
            validated_data['formData'] = {
                **default_form_data(original_id),
                **(validated_data.get('formData') or {}),
            }
        return super().create(validated_data)


class ConnectionSerializer(serializers.ModelSerializer):

    class Meta:
        model = Connection
        fields = '__all__'

    def validate(self, attrs):
        """
        The interactive drag-connect endpoint used to have no server-side
        checks at all (only the frontend's client-side rejectInvalidConnection
        gated it) — a race between a duplicate CONNECTION event and its own
        in-flight POST could get two identical rows past that client-side
        check, and Connection had no DB constraint to catch it either, so a
        node like Merge (max 2 inputs) could silently end up with 3+ incoming
        connections and its own "too many wires" UI would show instead of the
        real join/preview panel. Mirrors the same evaluate_connection() rules
        materialize_graph() already enforces for AI-assistant-proposed edges.
        """
        from .ai_assistant.connection_rules import evaluate_connection

        workflow = attrs.get('workflow') or getattr(self.instance, 'workflow', None)
        source_id = attrs.get('sourceId', getattr(self.instance, 'sourceId', None))
        target_id = attrs.get('targetId', getattr(self.instance, 'targetId', None))
        if workflow is None or not source_id or not target_id:
            return attrs

        # A caller can only wire connections within a workflow they own.
        request = self.context.get('request')
        user = getattr(request, 'user', None) if request else None
        if user is not None and workflow.user_id != user.id:
            raise serializers.ValidationError({'workflow': 'Workflow not found.'})

        node_types = dict(
            NodeItem.objects.filter(workflow=workflow).values_list('html_id', 'original_id')
        )
        existing_source_ids = (
            Connection.objects.filter(workflow=workflow, targetId=target_id)
            .exclude(pk=getattr(self.instance, 'pk', None))
            .values_list('sourceId', flat=True)
        )
        allowed, reason = evaluate_connection(
            node_types.get(source_id),
            node_types.get(target_id),
            (node_types.get(sid) for sid in existing_source_ids),
        )
        if not allowed:
            raise serializers.ValidationError(reason or 'This connection is not allowed.')
        return attrs


class WorkflowRunSerializer(serializers.ModelSerializer):
    workflow_id = serializers.IntegerField(source="workflow.id", read_only=True)

    class Meta:
        model = WorkflowRun
        fields = [
            "id",
            "workflow_id",
            "triggered_by",
            "status",
            "started_at",
            "finished_at",
            "error_message",
            "node_logs",
            "pause_requested",
            "current_node_html_id",
            "created",
        ]
        read_only_fields = fields


# --- Response/request-only serializers below: the views they document build
# plain dict payloads by hand (not via a ModelSerializer instance), so these
# exist purely to give drf-spectacular an accurate schema. ---


class WorkflowRunDetailSerializer(WorkflowRunSerializer):
    """WorkflowRunSerializer plus the poll-fallback WebSocket URL."""

    ws_url = serializers.CharField(read_only=True)

    class Meta(WorkflowRunSerializer.Meta):
        fields = WorkflowRunSerializer.Meta.fields + ["ws_url"]
        read_only_fields = fields


class WorkflowBulkDeleteRequestSerializer(serializers.Serializer):
    ids = serializers.ListField(child=serializers.IntegerField())


class WorkflowBulkDeleteResponseSerializer(serializers.Serializer):
    deleted = serializers.ListField(child=serializers.IntegerField())


class WorkflowRunStartRequestSerializer(serializers.Serializer):
    start_node_html_id = serializers.CharField(required=False, allow_null=True, allow_blank=True)
    on_failure = serializers.ChoiceField(choices=["stop", "continue"], required=False, default="stop")


class WorkflowRunStartResponseSerializer(serializers.Serializer):
    run_id = serializers.IntegerField()
    workflow_id = serializers.IntegerField()
    status = serializers.CharField()
    ws_url = serializers.CharField()


class WorkflowRunPauseResponseSerializer(serializers.Serializer):
    run_id = serializers.IntegerField()
    status = serializers.CharField()
    pause_requested = serializers.BooleanField(required=False)
    message = serializers.CharField()


class WorkflowRunResumeRequestSerializer(serializers.Serializer):
    on_failure = serializers.ChoiceField(choices=["stop", "continue"], required=False, default="stop")


class WorkflowRunResumeResponseSerializer(serializers.Serializer):
    run_id = serializers.IntegerField()
    workflow_id = serializers.IntegerField()
    status = serializers.CharField()
    current_node_html_id = serializers.CharField(allow_null=True, required=False)
    ws_url = serializers.CharField()
    message = serializers.CharField()


class WorkflowAssistantRequestSerializer(serializers.Serializer):
    prompt = serializers.CharField(required=False, allow_blank=True)
    document_ids = serializers.ListField(child=serializers.IntegerField(), required=False)


class PythonCodeGenerateRequestSerializer(serializers.Serializer):
    prompt = serializers.CharField(required=False, allow_blank=True)
    context = serializers.DictField(required=False)


class PythonCodeGenerateResponseSerializer(serializers.Serializer):
    code = serializers.CharField()


class DownloadFileRequestSerializer(serializers.Serializer):
    filename = serializers.CharField()


class ReadSqlListTablesRequestSerializer(serializers.Serializer):
    db_type = serializers.ChoiceField(choices=["postgresql", "mysql"])
    host = serializers.CharField()
    port = serializers.IntegerField(required=False, allow_null=True)
    database = serializers.CharField()
    username = serializers.CharField()
    password = serializers.CharField(required=False, allow_blank=True)
