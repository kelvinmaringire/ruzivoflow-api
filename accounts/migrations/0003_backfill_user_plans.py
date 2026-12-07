from django.db import migrations


def backfill_user_plans(apps, schema_editor):
    Plan = apps.get_model("pricing", "Plan")
    ExtendedUser = apps.get_model("accounts", "ExtendedUser")
    starter = Plan.objects.filter(is_default=True).first()
    if starter is None:
        starter = Plan.objects.filter(slug="starter").first()
    if starter is None:
        return
    ExtendedUser.objects.filter(plan__isnull=True).update(plan=starter)


def noop(apps, schema_editor):
    pass


class Migration(migrations.Migration):

    dependencies = [
        ("accounts", "0002_extendeduser_plan"),
        ("pricing", "0002_seed_plans"),
    ]

    operations = [
        migrations.RunPython(backfill_user_plans, noop),
    ]
