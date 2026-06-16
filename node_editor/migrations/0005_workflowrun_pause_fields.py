from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("node_editor", "0004_workflowschedule_workflowrun"),
    ]

    operations = [
        migrations.AddField(
            model_name="workflowrun",
            name="current_node_html_id",
            field=models.CharField(blank=True, default="", max_length=30),
        ),
        migrations.AddField(
            model_name="workflowrun",
            name="pause_requested",
            field=models.BooleanField(default=False),
        ),
        migrations.AlterField(
            model_name="workflowrun",
            name="status",
            field=models.CharField(
                choices=[
                    ("pending", "Pending"),
                    ("running", "Running"),
                    ("paused", "Paused"),
                    ("success", "Success"),
                    ("failed", "Failed"),
                    ("partial", "Partial"),
                ],
                default="pending",
                max_length=16,
            ),
        ),
    ]
