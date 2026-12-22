from django.db import migrations
from pgvector.django import VectorExtension


class Migration(migrations.Migration):
    """Enable the pgvector extension (CREATE EXTENSION IF NOT EXISTS vector).

    Needs the database image to ship pgvector - see docker/postgres/Dockerfile.
    Later migrations can then use pgvector.django.VectorField.
    """

    dependencies = [
        ("node_editor", "0012_widen_node_html_id"),
    ]

    operations = [
        VectorExtension(),
    ]
