"""``AssistantRun``: one row per AI assistant request.

Its primary key is also the LangSmith trace id, so a row, the ``run_id`` in
the API response and the trace in LangSmith are the same request.
``node_editor/models.py`` imports it so Django finds it.
"""
import uuid

from django.conf import settings
from django.db import models


class AssistantRun(models.Model):
    class Status(models.TextChoices):
        OK = "ok"
        INPUT_ERROR = "input_error"
        UNAVAILABLE = "unavailable"
        ERROR = "error"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
        related_name="assistant_runs",
    )
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    kind = models.CharField(max_length=20, help_text="chat or build")
    status = models.CharField(max_length=20, choices=Status.choices)
    error_type = models.CharField(max_length=100, blank=True)
    latency_ms = models.PositiveIntegerField()
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    cost_usd = models.DecimalField(
        max_digits=12, decimal_places=8, null=True, blank=True,
        help_text="Empty when a model used has no known price.",
    )
    models_used = models.JSONField(default=dict, help_text="Tokens and cost per model.")
    feedback_score = models.SmallIntegerField(null=True, blank=True, help_text="1 thumbs up, 0 thumbs down")
    feedback_comment = models.TextField(blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["user", "created_at"])]

    def __str__(self):
        return f"{self.kind} {self.status} {self.id}"
