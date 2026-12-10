"""Widen NodeItem.html_id (and the run's current-node pointer) to 64 chars.

The canvas builds a node's html_id as ``<original_id><ms timestamp>`` - the
timestamp alone is 13 digits. With ``html_id`` capped at 30, any node whose id
is longer than 17 characters failed to add with a 400 (``text_classification``
-> 32 chars, ``sentiment_analysis`` -> 31). Duplicating such a node failed the
same way.
"""
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("node_editor", "0011_nodecategory_text_ai"),
    ]

    operations = [
        migrations.AlterField(
            model_name="nodeitem",
            name="html_id",
            field=models.CharField(max_length=64, unique=True),
        ),
        migrations.AlterField(
            model_name="workflowrun",
            name="current_node_html_id",
            field=models.CharField(blank=True, default="", max_length=64),
        ),
    ]
