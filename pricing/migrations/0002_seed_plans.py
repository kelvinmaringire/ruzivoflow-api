from django.db import migrations

from pricing.models import STARTER_DISABLED_NODE_HTML_IDS


def seed_plans(apps, schema_editor):
    Plan = apps.get_model("pricing", "Plan")
    Plan.objects.update_or_create(
        slug="starter",
        defaults={
            "name": "Starter",
            "is_default": True,
            "max_workflows": 5,
            "ai_assistant_enabled": False,
            "disabled_node_html_ids": list(STARTER_DISABLED_NODE_HTML_IDS),
        },
    )
    Plan.objects.update_or_create(
        slug="pro",
        defaults={
            "name": "Pro",
            "is_default": False,
            "max_workflows": None,
            "ai_assistant_enabled": True,
            "disabled_node_html_ids": [],
        },
    )


def unseed_plans(apps, schema_editor):
    Plan = apps.get_model("pricing", "Plan")
    Plan.objects.filter(slug__in=["starter", "pro"]).delete()


class Migration(migrations.Migration):

    dependencies = [
        ("pricing", "0001_initial"),
    ]

    operations = [
        migrations.RunPython(seed_plans, unseed_plans),
    ]
