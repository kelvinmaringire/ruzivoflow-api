from wagtail_modeladmin.options import (
    ModelAdmin,
    ModelAdminGroup,
    modeladmin_register,
)

from .models import Connection, Node, NodeCategory, NodeItem, Workflow


class NodeCategoryAdmin(ModelAdmin):
    model = NodeCategory
    menu_label = "Node categories"
    menu_icon = "folder-open-inverse"
    list_display = ("name", "icon", "header_class")
    search_fields = ("name", "description")
    ordering = ("id",)


class NodeAdmin(ModelAdmin):
    model = Node
    menu_label = "Nodes (catalog)"
    menu_icon = "snippet"
    list_display = ("name", "category", "html_id", "type", "order", "show", "disabled")
    list_filter = ("category", "show", "disabled", "type")
    search_fields = ("name", "html_id", "type")
    ordering = ("order", "name")


class WorkflowAdmin(ModelAdmin):
    model = Workflow
    menu_label = "Workflows"
    menu_icon = "list-ul"
    list_display = ("name", "user", "created", "updated")
    list_filter = ("created", "updated")
    search_fields = ("name", "description", "user__username", "user__email")
    ordering = ("-created", "-updated")


class NodeItemAdmin(ModelAdmin):
    model = NodeItem
    menu_label = "Node items"
    menu_icon = "placeholder"
    list_display = (
        "name",
        "workflow",
        "node",
        "original_id",
        "html_id",
        "parent",
        "edited",
        "created",
        "updated",
    )
    list_filter = ("workflow", "node", "original_id", "edited", "type", "created")
    search_fields = (
        "name",
        "html_id",
        "original_id",
        "original_name",
        "filename",
    )
    ordering = ("workflow", "name")


class ConnectionAdmin(ModelAdmin):
    model = Connection
    menu_label = "Connections"
    menu_icon = "link"
    list_display = ("workflow", "sourceId", "targetId", "id")
    list_filter = ("workflow",)
    search_fields = ("sourceId", "targetId")
    ordering = ("workflow", "id")


class NodeEditorAdminGroup(ModelAdminGroup):
    menu_label = "Node editor"
    menu_icon = "cogs"
    menu_order = 210
    items = (
        WorkflowAdmin,
        NodeAdmin,
        NodeItemAdmin,
        ConnectionAdmin,
        NodeCategoryAdmin,
    )


modeladmin_register(NodeEditorAdminGroup)
