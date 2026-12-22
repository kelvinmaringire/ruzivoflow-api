"""Tables of the AI assistant's memory: LangGraph's PostgresSaver checkpoints.

PostgresSaver owns these tables and their schema (it versions them in
``checkpoint_migrations``), so this only calls its ``setup()``. It runs again
safely, and later LangGraph upgrades migrate the tables the same way.
"""
from django.db import migrations

TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "checkpoint_migrations")


def create_tables(apps, schema_editor):
    from node_editor.ai_assistant.graphs.checkpointer import setup_checkpointer

    # The migrating database's settings, so `manage.py test` sets up the test database.
    setup_checkpointer(schema_editor.connection.settings_dict)


def drop_tables(apps, schema_editor):
    for table in TABLES:
        schema_editor.execute(f"DROP TABLE IF EXISTS {schema_editor.quote_name(table)}")


class Migration(migrations.Migration):

    dependencies = [
        ("node_editor", "0015_assistant_run"),
    ]

    operations = [
        migrations.RunPython(create_tables, drop_tables),
    ]
