import django.db.models.deletion
import wagtail.fields
from django.db import migrations, models


def seed_plans(apps, schema_editor):
    from pricing.models import STARTER_DISABLED_NODE_HTML_IDS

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


def create_pricing_page(apps, schema_editor):
    # Uses the live model classes (not the historical apps.get_model shim) because
    # Wagtail's tree insertion (add_child) and revision publishing aren't available
    # on migration-state models. This migration creates the PricingPage schema with
    # every current field in a single CreateModel, so the live model's INSERT always
    # matches the columns that exist at this point — no field-ordering hazard.
    #
    # HomePage itself needs the same guarantee, which is why this migration
    # depends on home's latest schema migration below (not just 0013): the
    # live HomePage model reflects every field the app has today, and
    # add_child()'s internal page-save path (Page.get_default_locale() ->
    # parent.specific_class.objects.defer().get(...) — a no-arg .defer()
    # defers nothing) always re-fetches a fully-loaded HomePage instance.
    # There's no query-shaping on our end that avoids that; the DB schema
    # has to already match the live model by the time this runs.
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

    replaces = [
        ("pricing", "0001_initial"),
        ("pricing", "0002_seed_plans"),
        ("pricing", "0003_create_pricing_page"),
        ("pricing", "0004_add_scheduler_to_starter"),
        ("pricing", "0005_add_hero_faqs_cta_fields"),
    ]

    initial = True

    dependencies = [
        # Must be home's latest schema migration, not just 0013 — see the
        # comment in create_pricing_page() above for why.
        ("home", "0014_homepage_audiences_homepage_capabilities_and_more"),
        ("wagtailcore", "0095_groupsitepermission"),
        ("wagtailimages", "0027_image_description"),
    ]

    operations = [
        migrations.CreateModel(
            name="Plan",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("slug", models.SlugField(max_length=32, unique=True)),
                ("name", models.CharField(max_length=64)),
                ("is_default", models.BooleanField(default=False, help_text="Exactly one plan should be the default for new users.")),
                ("max_workflows", models.PositiveIntegerField(blank=True, help_text="Null means unlimited workflows.", null=True)),
                ("ai_assistant_enabled", models.BooleanField(default=False)),
                ("disabled_node_html_ids", models.JSONField(blank=True, default=list, help_text='Node catalog html_id values gated for this plan, e.g. ["python_code"].')),
            ],
            options={
                "ordering": ["id"],
            },
        ),
        migrations.CreateModel(
            name="PricingPage",
            fields=[
                ("page_ptr", models.OneToOneField(auto_created=True, on_delete=django.db.models.deletion.CASCADE, parent_link=True, primary_key=True, serialize=False, to="wagtailcore.page")),
                ("pageTitle", models.CharField(default="Pricing", max_length=120)),
                ("pageTagline", models.CharField(blank=True, default="", max_length=200)),
                ("pageSubtitle", models.TextField(blank=True, default="")),
                ("heroImage", models.ForeignKey(blank=True, help_text="Illustration shown beside the hero copy.", null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="+", to="wagtailimages.image")),
                ("currency", models.CharField(default="ZAR", max_length=8)),
                ("currencySymbol", models.CharField(default="R", max_length=8)),
                ("yearlyDiscountPercent", models.PositiveIntegerField(default=33, help_text="Auto-calculated on save from the highlighted plan's monthly vs. yearly price — not directly editable.")),
                ("comparisonNote", models.TextField(blank=True, default="")),
                ("faqsTitle", models.CharField(blank=True, default="Frequently asked questions", max_length=120)),
                ("bottomCtaTitle", models.CharField(blank=True, default="Ready to build a workflow?", max_length=120)),
                ("bottomCtaText", models.TextField(blank=True, default="Open the node editor, connect Read → Transform → Chart → Export, and ship results without writing boilerplate.")),
                ("plans", wagtail.fields.StreamField([("plan", 17)], blank=True, block_lookup={0: ("wagtail.blocks.CharBlock", (), {"help_text": "Plan id, e.g. starter / pro / enterprise.", "max_length": 32, "required": True}), 1: ("wagtail.blocks.CharBlock", (), {"max_length": 64, "required": True}), 2: ("wagtail.blocks.CharBlock", (), {"max_length": 64, "required": False}), 3: ("wagtail.blocks.BooleanBlock", (), {"default": False, "required": False}), 4: ("wagtail.blocks.TextBlock", (), {"required": True}), 5: ("wagtail.blocks.IntegerBlock", (), {"required": False}), 6: ("wagtail.blocks.StructBlock", [[("monthly", 5), ("yearly", 5)]], {"required": False}), 7: ("wagtail.blocks.StructBlock", [[("monthly", 2), ("yearly", 2)]], {"required": False}), 8: ("wagtail.blocks.ChoiceBlock", [], {"choices": [("primary", "Primary"), ("outline", "Outline")]}), 9: ("wagtail.blocks.CharBlock", (), {"help_text": "Frontend route name, e.g. register (maps to cta.to.name).", "max_length": 64, "required": False}), 10: ("wagtail.blocks.CharBlock", (), {"help_text": "Special action such as tawk.", "max_length": 32, "required": False}), 11: ("wagtail.blocks.TextBlock", (), {"help_text": "Prefill message for contact actions.", "required": False}), 12: ("wagtail.blocks.StructBlock", [[("label", 1), ("kind", 8), ("to_name", 9), ("action", 10), ("message", 11)]], {"required": True}), 13: ("wagtail.blocks.CharBlock", (), {"max_length": 200, "required": True}), 14: ("wagtail.blocks.BooleanBlock", (), {"default": True, "required": False}), 15: ("wagtail.blocks.StructBlock", [[("text", 13), ("included", 14)]], {}), 16: ("wagtail.blocks.ListBlock", (15,), {"default": []}), 17: ("wagtail.blocks.StructBlock", [[("id", 0), ("name", 1), ("badge", 2), ("highlighted", 3), ("description", 4), ("price", 6), ("priceLabel", 7), ("cta", 12), ("features", 16)]], {})}, null=True)),
                ("faqs", wagtail.fields.StreamField([("faq", 3)], blank=True, block_lookup={0: ("wagtail.blocks.CharBlock", (), {"max_length": 64, "required": True}), 1: ("wagtail.blocks.CharBlock", (), {"max_length": 200, "required": True}), 2: ("wagtail.blocks.TextBlock", (), {"required": True}), 3: ("wagtail.blocks.StructBlock", [[("id", 0), ("question", 1), ("answer", 2)]], {})}, null=True)),
            ],
            options={
                "verbose_name": "Pricing page",
            },
            bases=("wagtailcore.page",),
        ),
        migrations.RunPython(seed_plans, unseed_plans),
        migrations.RunPython(create_pricing_page, remove_pricing_page),
        migrations.RunPython(add_scheduler_to_starter, remove_scheduler_from_starter),
    ]
