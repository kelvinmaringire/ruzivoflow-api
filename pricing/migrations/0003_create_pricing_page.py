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
        ("home", "0013_homepage_legal_streamfield"),
        ("wagtailcore", "0095_groupsitepermission"),
    ]

    operations = [
        migrations.RunPython(create_pricing_page, remove_pricing_page),
    ]
