from django.db import migrations


def add_scheduler_to_starter(apps, schema_editor):
    Plan = apps.get_model("pricing", "Plan")
    starter = Plan.objects.filter(slug="starter").first()
    if starter is None:
        return
    ids = list(starter.disabled_node_html_ids or [])
    if "scheduler" not in ids:
        ids.append("scheduler")
        starter.disabled_node_html_ids = ids
        starter.save(update_fields=["disabled_node_html_ids"])


def remove_scheduler_from_starter(apps, schema_editor):
    Plan = apps.get_model("pricing", "Plan")
    starter = Plan.objects.filter(slug="starter").first()
    if starter is None:
        return
    ids = [x for x in (starter.disabled_node_html_ids or []) if x != "scheduler"]
    starter.disabled_node_html_ids = ids
    starter.save(update_fields=["disabled_node_html_ids"])


class Migration(migrations.Migration):

    dependencies = [
        ("pricing", "0003_create_pricing_page"),
    ]

    operations = [
        migrations.RunPython(add_scheduler_to_starter, remove_scheduler_from_starter),
    ]
