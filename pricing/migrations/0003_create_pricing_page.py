from django.db import migrations


def create_pricing_page(apps, schema_editor):
    from home.models import HomePage
    from pricing.defaults import DEFAULT_FAQS, DEFAULT_PLAN_CARDS, DEFAULT_PRICING_PAGE
    from pricing.models import PricingPage

    if PricingPage.objects.filter(slug="pricing").exists():
        return

    home = HomePage.objects.first()
    if home is None:
        return

    page = PricingPage(
        title="Pricing",
        draft_title="Pricing",
        slug="pricing",
        live=True,
        **DEFAULT_PRICING_PAGE,
        plans=DEFAULT_PLAN_CARDS,
        faqs=DEFAULT_FAQS,
    )
    home.add_child(instance=page)
    revision = page.save_revision()
    revision.publish()


def remove_pricing_page(apps, schema_editor):
    from pricing.models import PricingPage

    for page in PricingPage.objects.filter(slug="pricing"):
        page.delete()


class Migration(migrations.Migration):

    dependencies = [
        ("pricing", "0002_seed_plans"),
        # Must be home's latest schema migration, not just 0013 — HomePage.
        # objects.first() below, and Wagtail's internal add_child() page-save
        # path, both eagerly select every field on the live HomePage model
        # (e.g. audiences/capabilities, added by home.0014+), so the DB
        # schema needs to already match it by the time this runs. See
        # 0001_squashed_0005_add_hero_faqs_cta_fields.py for the same fix.
        ("home", "0014_homepage_audiences_homepage_capabilities_and_more"),
        ("wagtailcore", "0095_groupsitepermission"),
    ]

    operations = [
        migrations.RunPython(create_pricing_page, remove_pricing_page),
    ]
