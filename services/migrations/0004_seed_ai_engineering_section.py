"""Seed the Services page, including the AI engineering section.

Kept apart from the schema migration: Postgres refuses to build 0003's deferred
indexes once rows have been written in the same transaction.
"""
import json

from django.db import migrations


STREAM_FIELDS = ["aiPillars", "aiSteps", "aiTools", "aiCtaButtons"]


def seed_services_page(apps, schema_editor):
    """Create the Services page on a fresh install, or add the AI section to it.

    Uses the live model classes (Wagtail's add_child and revision publishing
    aren't available on migration-state models), so it must stay in a
    data migration after all schema changes. Move it again if ServicesPage gains
    more fields.
    """
    from home.models import HomePage
    from services import defaults
    from services.models import ServicesPage

    ai_content = {
        **defaults.DEFAULT_AI_SECTION,
        "aiPillars": defaults.DEFAULT_AI_PILLARS,
        "aiSteps": defaults.DEFAULT_AI_STEPS,
        "aiTools": defaults.DEFAULT_AI_TOOLS,
        "aiCtaButtons": defaults.DEFAULT_AI_CTA_BUTTONS,
    }

    existing = ServicesPage.objects.filter(slug="services").first()
    if existing is not None:
        for name, value in ai_content.items():
            setattr(existing, name, value)
        existing.save(update_fields=list(ai_content))
        _patch_latest_revision(existing, list(ai_content))
        return

    home = HomePage.objects.first()
    if home is None:
        return

    page = ServicesPage(
        title="Services",
        draft_title="Services",
        slug="services",
        live=True,
        **defaults.DEFAULT_SERVICES_PAGE,
        **ai_content,
        services=defaults.DEFAULT_SERVICE_CARDS,
        hostingFeatures=defaults.DEFAULT_HOSTING_FEATURES,
        hostingCtaButtons=defaults.DEFAULT_HOSTING_CTA_BUTTONS,
    )
    home.add_child(instance=page)
    page.save_revision().publish()


def _patch_latest_revision(page, names):
    """Carry the new fields into the latest revision.

    The Wagtail editor loads that revision, so without this the next save in the
    admin would blank the content seeded above.
    """
    revision = page.latest_revision
    if revision is None:
        return

    for name in names:
        value = getattr(page, name)
        if name in STREAM_FIELDS:
            value = json.dumps(list(value.raw_data))
        revision.content[name] = value
    revision.save(update_fields=["content"])


def backwards_noop(apps, schema_editor):
    """Rolling back only drops the columns — it must not delete the page."""


class Migration(migrations.Migration):

    dependencies = [
        ("services", "0003_ai_engineering_section"),
        # seed_services_page() uses the live HomePage model, so home's schema
        # has to be complete, and saving a page writes to the search index.
        ("home", "0029_legal_product_and_services"),
        ("wagtailsearch", "0010_add_text_fields"),
    ]

    operations = [
        migrations.RunPython(seed_services_page, backwards_noop),
    ]
