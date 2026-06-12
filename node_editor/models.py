from django.db import models, transaction
from django.db.models.signals import post_save, post_delete
from django.dispatch import receiver
from django.contrib.auth.models import User

from wagtail.images.models import Image
from wagtail.documents.models import Document


class NodeCategory(models.Model):
    name = models.CharField(max_length=30)
    icon = models.CharField(max_length=30)
    description = models.TextField(null=True, blank=True)
    header_class = models.CharField(max_length=20, default="bg-primary")

    def __str__(self):
        return self.name

    class Meta:
        ordering = ['id']


class Node(models.Model):
    name = models.CharField(max_length=15)
    category = models.ForeignKey(NodeCategory, on_delete=models.SET_NULL, null=True)
    html_id = models.CharField(max_length=15)
    type = models.CharField(max_length=20)
    icon = models.ForeignKey(Image, on_delete=models.SET_NULL, null=True)
    order = models.IntegerField()
    show = models.BooleanField(default=True)
    disabled = models.BooleanField(default=False)

    def __str__(self):
        return self.name

    class Meta:
        verbose_name = "Node"
        verbose_name_plural = "Nodes"
        ordering = ["order", "name"]


class Workflow(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    name = models.CharField(max_length=18)
    description = models.TextField(max_length=200, null=True, blank=True)
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.name

    class Meta:
        ordering = ['-created', '-updated']


class NodeItem(models.Model):
    parent = models.ForeignKey('self', null=True, blank=True, related_name='children', on_delete=models.CASCADE)
    workflow = models.ForeignKey(Workflow, on_delete=models.CASCADE)
    node = models.ForeignKey(Node, on_delete=models.CASCADE)
    original_name = models.CharField(max_length=15)
    filename = models.CharField(max_length=40, null=True)
    original_id = models.CharField(max_length=15)
    name = models.CharField(max_length=15)
    html_id = models.CharField(max_length=30, unique=True)
    icon = models.ForeignKey(Image, on_delete=models.SET_NULL, null=True, blank=True)
    type = models.CharField(max_length=20)
    data_type = models.CharField(max_length=20, null=True)
    style_object = models.JSONField(null=True, blank=True)
    response_data = models.JSONField(null=True, blank=True)
    formData = models.JSONField(null=True, blank=True)
    edited = models.BooleanField(default=False)
    created = models.DateField(auto_now_add=True)
    updated = models.DateField(auto_now=True)

    class Meta:
        ordering = ['name']

    def __str__(self):
        return f"{self.name} ({self.html_id})"

    def get_ancestors(self):
        ancestors = []
        node = self
        while node.parent:
            ancestors.append(node.parent)
            node = node.parent
        return ancestors

    def get_descendants(self):
        descendants = []
        nodes_to_check = list(self.children.all())
        while nodes_to_check:
            node = nodes_to_check.pop(0)
            descendants.append(node)
            nodes_to_check.extend(node.children.all())
        return descendants

    def delete(self, *args, **kwargs):
        # Use transaction to ensure all deletions succeed or fail together
        with transaction.atomic():
            # Delete associated connections
            Connection.objects.filter(workflow=self.workflow, sourceId=self.html_id).delete()
            Connection.objects.filter(workflow=self.workflow, targetId=self.html_id).delete()

            # Delete associated documents
            Document.objects.filter(title=self.html_id).delete()

            # Delete the NodeItem itself
            super(NodeItem, self).delete(*args, **kwargs)


class Connection(models.Model):
    workflow = models.ForeignKey(Workflow, on_delete=models.CASCADE)
    sourceId = models.CharField(max_length=30)
    targetId = models.CharField(max_length=30)

    def __str__(self):
        return f'{self.sourceId} -> {self.targetId}'


@receiver(post_save, sender=Connection)
def connection_post_save_set_parent(sender, instance, created, **kwargs):
    """On new connection, set target NodeItem's parent to source NodeItem."""
    if not created:
        return
    source = NodeItem.objects.filter(
        workflow=instance.workflow, html_id=instance.sourceId
    ).first()
    target = NodeItem.objects.filter(
        workflow=instance.workflow, html_id=instance.targetId
    ).first()
    if target and source:
        target.parent = source
        target.save(update_fields=["parent"])

        # If target is a Save file node, init from parent's parquet
        if target.original_id == "save_file":
            from node_editor.utils.data.save_file import init_save_file_from_parent
            target.response_data = init_save_file_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "filter":
            from node_editor.utils.data.filter import init_filter_from_parent
            target.response_data = init_filter_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "cleaning":
            from node_editor.utils.data.cleaning import init_cleaning_from_parent
            target.response_data = init_cleaning_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "aggregation":
            from node_editor.utils.data.aggregation import init_aggregation_from_parent
            target.response_data = init_aggregation_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "bar_chart":
            from node_editor.utils.visualization.bar_chart import init_bar_chart_from_parent
            target.response_data = init_bar_chart_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "line_chart":
            from node_editor.utils.visualization.line_chart import init_line_chart_from_parent
            target.response_data = init_line_chart_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "scatter_plot":
            from node_editor.utils.visualization.scatter_plot import init_scatter_plot_from_parent
            target.response_data = init_scatter_plot_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "pie_chart":
            from node_editor.utils.visualization.pie_chart import init_pie_chart_from_parent
            target.response_data = init_pie_chart_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "heatmap":
            from node_editor.utils.visualization.heatmap import init_heatmap_from_parent
            target.response_data = init_heatmap_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "time_series":
            from node_editor.utils.visualization.time_series import init_time_series_from_parent
            target.response_data = init_time_series_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "box_plot":
            from node_editor.utils.visualization.box_plot import init_box_plot_from_parent
            target.response_data = init_box_plot_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "treemap":
            from node_editor.utils.visualization.treemap import init_treemap_from_parent
            target.response_data = init_treemap_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "inspect":
            from node_editor.utils.data.inspect import init_inspect_from_parent
            target.response_data = init_inspect_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "schema_editor":
            from node_editor.utils.data.schema_editor import init_schema_editor_from_parent
            target.response_data = init_schema_editor_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("merge", "join", "join_merge"):
            from node_editor.utils.data.merge import init_merge_from_parent
            target.response_data = init_merge_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "fuzzy_join":
            from node_editor.utils.miscellaneous.fuzzy_join import init_fuzzy_join_from_parent
            target.response_data = init_fuzzy_join_from_parent(target)
            target.save(update_fields=["response_data"])


@receiver(post_delete, sender=Connection)
def connection_post_delete_clear_parent(sender, instance, **kwargs):
    """On connection delete, reset target NodeItem: clear parent, parquet, form_data, response_data."""
    target = NodeItem.objects.filter(
        workflow=instance.workflow, html_id=instance.targetId
    ).first()
    if target:
        Document.objects.filter(title=target.html_id).delete()
        target.parent = None
        target.formData = None
        target.response_data = None
        target.save(update_fields=["parent", "formData", "response_data"])
