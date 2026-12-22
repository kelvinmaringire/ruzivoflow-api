from django.db import models, transaction
from django.db.models.signals import post_save, post_delete
from django.dispatch import receiver
from django.contrib.auth.models import User

from wagtail.images.models import Image

from .ai_assistant.RAG.database import RagChunk, RagDocument  # noqa: F401 (registers the models)
from .ai_assistant.observability.models import AssistantRun  # noqa: F401 (registers the model)


class NodeCategory(models.Model):
    name = models.CharField(max_length=30)
    icon = models.CharField(max_length=30)
    description = models.TextField(null=True, blank=True)
    header_class = models.CharField(max_length=20, default="bg-primary")
    order = models.IntegerField(
        default=0,
        help_text=(
            "Position in the editor's node library, low to high. Existing "
            "categories are spaced ten apart so a new one can be slotted "
            "between two others without renumbering the rest."
        ),
    )

    def __str__(self):
        return self.name

    class Meta:
        verbose_name = "Node category"
        verbose_name_plural = "Node categories"
        # The library renders categories in the order the API returns them, so
        # this ordering is what the user actually sees. `id` only breaks ties.
        ordering = ['order', 'id']


class Node(models.Model):
    name = models.CharField(max_length=20)
    category = models.ForeignKey(NodeCategory, on_delete=models.SET_NULL, null=True)
    html_id = models.CharField(max_length=20)
    type = models.CharField(max_length=20)
    icon = models.ForeignKey(Image, on_delete=models.SET_NULL, null=True)
    order = models.IntegerField()
    show = models.BooleanField(default=True)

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

    def delete(self, *args, **kwargs):
        """
        CASCADE deletes NodeItem rows in SQL without calling NodeItem.delete(),
        so artifact cleanup must run here before the workflow row is removed.
        """
        from node_editor.utils.document_artifacts import delete_workflow_artifacts

        with transaction.atomic():
            delete_workflow_artifacts(self)
            super().delete(*args, **kwargs)

    class Meta:
        ordering = ['-created', '-updated']


class NodeItem(models.Model):
    parent = models.ForeignKey('self', null=True, blank=True, related_name='children', on_delete=models.CASCADE)
    workflow = models.ForeignKey(Workflow, on_delete=models.CASCADE)
    node = models.ForeignKey(Node, on_delete=models.CASCADE)
    original_name = models.CharField(max_length=20)
    original_id = models.CharField(max_length=20)
    name = models.CharField(max_length=20)
    # <original_id><13-digit ms timestamp>; original_id can be up to 20 chars
    # (e.g. text_classification), so 30 was too short.
    html_id = models.CharField(max_length=64, unique=True)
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
            from node_editor.utils.document_artifacts import delete_node_item_artifacts

            # Parent CASCADE would SQL-delete children without calling delete(),
            # leaving their Wagtail documents behind — clean them first.
            for child in reversed(list(self.get_descendants())):
                Connection.objects.filter(
                    workflow=self.workflow, sourceId=child.html_id
                ).delete()
                Connection.objects.filter(
                    workflow=self.workflow, targetId=child.html_id
                ).delete()
                delete_node_item_artifacts(child)

            Connection.objects.filter(workflow=self.workflow, sourceId=self.html_id).delete()
            Connection.objects.filter(workflow=self.workflow, targetId=self.html_id).delete()
            delete_node_item_artifacts(self)

            super(NodeItem, self).delete(*args, **kwargs)


class Connection(models.Model):
    workflow = models.ForeignKey(Workflow, on_delete=models.CASCADE)
    sourceId = models.CharField(max_length=30)
    targetId = models.CharField(max_length=30)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=['workflow', 'sourceId', 'targetId'],
                name='unique_connection_per_workflow',
            ),
        ]

    def __str__(self):
        return f'{self.sourceId} -> {self.targetId}'


class WorkflowRun(models.Model):
    TRIGGER_SOURCES = (
        ("schedule", "Schedule"),
        ("manual", "Manual"),
        ("api", "API"),
    )
    STATUSES = (
        ("pending", "Pending"),
        ("running", "Running"),
        ("paused", "Paused"),
        ("success", "Success"),
        ("failed", "Failed"),
        ("partial", "Partial"),
    )

    workflow = models.ForeignKey(Workflow, on_delete=models.CASCADE, related_name="runs")
    triggered_by = models.CharField(max_length=16, choices=TRIGGER_SOURCES, default="manual")
    status = models.CharField(max_length=16, choices=STATUSES, default="pending")
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    error_message = models.TextField(blank=True, default="")
    node_logs = models.JSONField(default=list, blank=True)
    pause_requested = models.BooleanField(default=False)
    current_node_html_id = models.CharField(max_length=64, blank=True, default="")
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created"]

    def __str__(self):
        return f"Run {self.id} workflow={self.workflow_id} ({self.status})"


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
        elif target.original_id in ("save_code", "saveCode"):
            from node_editor.save_code import init_save_code
            target.response_data = init_save_code(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("feature_select", "feature_selection"):
            from node_editor.utils.machine_learning.feature_select import init_feature_select_from_parent
            target.response_data = init_feature_select_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "split_data":
            from node_editor.utils.machine_learning.split_data import init_split_data_from_parent
            target.response_data = init_split_data_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("preprocess", "Preprocess", "preprocessing"):
            from node_editor.utils.machine_learning.preprocess import init_preprocess_from_parent
            target.response_data = init_preprocess_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "train":
            from node_editor.utils.machine_learning.train import init_train_from_parent
            target.response_data = init_train_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("evaluation", "evaluate"):
            from node_editor.utils.machine_learning.evaluation import init_evaluation_from_parent
            target.response_data = init_evaluation_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id == "predict":
            from node_editor.utils.machine_learning.predict import init_predict_from_parent
            target.response_data = init_predict_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("cross_validation", "cross_validate"):
            from node_editor.utils.machine_learning.cross_validation import init_cross_validation_from_parent
            target.response_data = init_cross_validation_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("feature_rank", "feature_importance"):
            from node_editor.utils.machine_learning.feature_rank import init_feature_rank_from_parent
            target.response_data = init_feature_rank_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("clustering", "cluster"):
            from node_editor.utils.machine_learning.clustering import init_clustering_from_parent
            target.response_data = init_clustering_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("send_mail", "SendMail"):
            from node_editor.utils.miscellaneous.send_mail import init_send_mail_from_parent
            target.response_data = init_send_mail_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("text_cleaner", "textCleaner", "clean_text"):
            from node_editor.utils.text_ai.text_cleaner import init_text_cleaner_from_parent
            target.response_data = init_text_cleaner_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in (
            "save_document", "saveDocument", "write_document",
        ):
            from node_editor.utils.text_ai.save_document import (
                init_save_document_from_parent,
            )
            target.response_data = init_save_document_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in (
            "ner", "named_entity_recognition", "extract_entities",
        ):
            from node_editor.utils.text_ai.ner import init_ner_from_parent
            target.response_data = init_ner_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in (
            "similarity_search", "similaritySearch", "search_similar",
        ):
            from node_editor.utils.text_ai.similarity_search import (
                init_similarity_search_from_parent,
            )
            target.response_data = init_similarity_search_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in (
            "sentiment_analysis", "sentimentAnalysis", "sentiment",
        ):
            from node_editor.utils.text_ai.sentiment_analysis import (
                init_sentiment_analysis_from_parent,
            )
            target.response_data = init_sentiment_analysis_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in (
            "text_classification", "textClassification", "classify_text",
        ):
            from node_editor.utils.text_ai.text_classification import (
                init_text_classification_from_parent,
            )
            target.response_data = init_text_classification_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("text_embedding", "textEmbedding", "embed_text"):
            from node_editor.utils.text_ai.text_embedding import (
                init_text_embedding_from_parent,
            )
            target.response_data = init_text_embedding_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("tokenizer", "tokenize", "Tokenizer"):
            from node_editor.utils.text_ai.tokenizer import init_tokenizer_from_parent
            target.response_data = init_tokenizer_from_parent(target)
            target.save(update_fields=["response_data"])
        elif target.original_id in ("condition_router", "conditional", "if_else", "branch"):
            from node_editor.utils.miscellaneous.condition_router import init_condition_router_from_parent
            target.response_data = init_condition_router_from_parent(target)
            target.save(update_fields=["response_data"])


@receiver(post_delete, sender=Workflow)
def workflow_post_delete_forget_ai_memory(sender, instance, **kwargs):
    """Delete the AI assistant's memory of the workflow (its LangGraph thread).

    post_delete also fires for workflows removed by a cascade (deleting their
    user), which skips Workflow.delete(). on_commit: a rolled-back delete keeps it.
    """
    from node_editor.ai_assistant.graphs import delete_workflow_memory

    workflow_id = instance.pk
    transaction.on_commit(lambda: delete_workflow_memory(workflow_id))


@receiver(post_delete, sender=Connection)
def connection_post_delete_clear_parent(sender, instance, **kwargs):
    """On connection delete, reset target NodeItem: clear parent, parquet, form_data, response_data."""
    target = NodeItem.objects.filter(
        workflow=instance.workflow, html_id=instance.targetId
    ).first()
    if target:
        from node_editor.utils.document_artifacts import delete_node_item_artifacts
        delete_node_item_artifacts(target)
        target.parent = None
        target.formData = None
        target.response_data = None
        target.save(update_fields=["parent", "formData", "response_data"])
