# Generated manually for workflow scheduling

from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ("node_editor", "0003_alter_nodeitem_name_alter_nodeitem_original_id_and_more"),
    ]

    operations = [
        migrations.CreateModel(
            name="WorkflowRun",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                (
                    "triggered_by",
                    models.CharField(
                        choices=[("schedule", "Schedule"), ("manual", "Manual"), ("api", "API")],
                        default="schedule",
                        max_length=16,
                    ),
                ),
                (
                    "status",
                    models.CharField(
                        choices=[
                            ("pending", "Pending"),
                            ("running", "Running"),
                            ("success", "Success"),
                            ("failed", "Failed"),
                            ("partial", "Partial"),
                        ],
                        default="pending",
                        max_length=16,
                    ),
                ),
                ("started_at", models.DateTimeField(blank=True, null=True)),
                ("finished_at", models.DateTimeField(blank=True, null=True)),
                ("error_message", models.TextField(blank=True, default="")),
                ("node_logs", models.JSONField(blank=True, default=list)),
                ("created", models.DateTimeField(auto_now_add=True)),
                (
                    "workflow",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="runs",
                        to="node_editor.workflow",
                    ),
                ),
            ],
            options={
                "ordering": ["-created"],
            },
        ),
        migrations.CreateModel(
            name="WorkflowSchedule",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("enabled", models.BooleanField(default=True)),
                (
                    "schedule_type",
                    models.CharField(
                        choices=[("cron", "Cron"), ("interval", "Interval"), ("once", "Once")],
                        default="cron",
                        max_length=16,
                    ),
                ),
                ("cron", models.CharField(blank=True, default="", max_length=120)),
                ("interval_seconds", models.PositiveIntegerField(blank=True, null=True)),
                ("run_at", models.DateTimeField(blank=True, null=True)),
                ("timezone_name", models.CharField(default="UTC", max_length=64)),
                (
                    "run_mode",
                    models.CharField(
                        choices=[
                            ("full_workflow", "Full workflow"),
                            ("from_scheduler", "From scheduler node"),
                        ],
                        default="from_scheduler",
                        max_length=32,
                    ),
                ),
                (
                    "on_failure",
                    models.CharField(
                        choices=[("stop", "Stop"), ("continue", "Continue")],
                        default="stop",
                        max_length=16,
                    ),
                ),
                ("max_retries", models.PositiveSmallIntegerField(default=0)),
                ("next_run_at", models.DateTimeField(blank=True, null=True)),
                ("last_run_at", models.DateTimeField(blank=True, null=True)),
                ("last_run_status", models.CharField(blank=True, default="", max_length=16)),
                ("created", models.DateTimeField(auto_now_add=True)),
                ("updated", models.DateTimeField(auto_now=True)),
                (
                    "last_run",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.SET_NULL,
                        related_name="+",
                        to="node_editor.workflowrun",
                    ),
                ),
                (
                    "node_item",
                    models.OneToOneField(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="workflow_schedule",
                        to="node_editor.nodeitem",
                    ),
                ),
                (
                    "workflow",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="schedules",
                        to="node_editor.workflow",
                    ),
                ),
            ],
            options={
                "ordering": ["-updated"],
            },
        ),
        migrations.AddField(
            model_name="workflowrun",
            name="schedule",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="runs",
                to="node_editor.workflowschedule",
            ),
        ),
    ]
