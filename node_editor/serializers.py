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

    def get_icon_url(self, obj):
        if obj.icon:
            request = self.context.get('request')
            icon_url = obj.icon.file.url
            return request.build_absolute_uri(icon_url)
        return None

    def get_disabled(self, obj):
        from pricing.entitlements import node_disabled_for_user

        request = self.context.get('request')
        user = getattr(request, 'user', None) if request else None
        return node_disabled_for_user(user, obj.html_id)


class WorkflowSerializer(serializers.ModelSerializer):

    class Meta:
        model = Workflow
        fields = '__all__'

    def create(self, validated_data):
        from pricing.entitlements import assert_can_create_workflow

        request = self.context.get('request')
        user = getattr(request, 'user', None) if request else None
        owner = validated_data.get('user') or user
        assert_can_create_workflow(owner)
        return super().create(validated_data)


class NodeItemSerializer(serializers.ModelSerializer):
    icon_url = serializers.SerializerMethodField('get_icon_url')

    class Meta:
        model = NodeItem
        fields = '__all__'
        # extra_kwargs = {'node_value': {'write_only': True}}

    def get_icon_url(self, obj):
        if obj.icon:
            request = self.context.get('request')
            icon_url = obj.icon.file.url
            return request.build_absolute_uri(icon_url)
        return None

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
