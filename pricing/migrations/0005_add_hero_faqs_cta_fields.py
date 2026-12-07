import django.db.models.deletion
from django.db import migrations, models


def seed_new_pricing_content(apps, schema_editor):
    from pricing.defaults import DEFAULT_PRICING_PAGE
    from pricing.models import PricingPage

    page = PricingPage.objects.filter(slug="pricing").first()
    if page is None:
        return

    page.faqsTitle = DEFAULT_PRICING_PAGE["faqsTitle"]
    page.bottomCtaTitle = DEFAULT_PRICING_PAGE["bottomCtaTitle"]
    page.bottomCtaText = DEFAULT_PRICING_PAGE["bottomCtaText"]
    # save() recomputes yearlyDiscountPercent from the highlighted plan's price.
    page.save()

    if page.live:
        revision = page.save_revision()
        revision.publish()


def unseed_new_pricing_content(apps, schema_editor):
    PricingPage = apps.get_model("pricing", "PricingPage")
    PricingPage.objects.filter(slug="pricing").update(
        faqsTitle="",
        bottomCtaTitle="",
        bottomCtaText="",
    )


class Migration(migrations.Migration):

    # Postgres raises "cannot CREATE INDEX ... because it has pending trigger
    # events" if the new heroImage FK (+ its auto-index) and the other schema
    # changes run in one transaction, because pricing_pricingpage already has
    # a deferred RI trigger from its page_ptr multi-table-inheritance FK.
    # Running non-atomically avoids the conflict.
    atomic = False

    dependencies = [
        ("pricing", "0004_add_scheduler_to_starter"),
        ("wagtailimages", "0027_image_description"),
    ]

    operations = [
        migrations.AddField(
            model_name="pricingpage",
            name="heroImage",
            field=models.ForeignKey(
                blank=True,
                help_text="Illustration shown beside the hero copy.",
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="+",
                to="wagtailimages.image",
            ),
        ),
        migrations.AddField(
            model_name="pricingpage",
            name="faqsTitle",
            field=models.CharField(blank=True, default="Frequently asked questions", max_length=120),
        ),
        migrations.AddField(
            model_name="pricingpage",
            name="bottomCtaTitle",
            field=models.CharField(blank=True, default="Ready to build a workflow?", max_length=120),
        ),
        migrations.AddField(
            model_name="pricingpage",
            name="bottomCtaText",
            field=models.TextField(
                blank=True,
                default=(
                    "Open the node editor, connect Read → Transform → Chart → Export, "
                    "and ship results without writing boilerplate."
                ),
            ),
        ),
        migrations.AlterField(
            model_name="pricingpage",
            name="yearlyDiscountPercent",
            field=models.PositiveIntegerField(
                default=33,
                help_text=(
                    "Auto-calculated on save from the highlighted plan's monthly vs. "
                    "yearly price — not directly editable."
                ),
            ),
        ),
        migrations.RunPython(seed_new_pricing_content, unseed_new_pricing_content),
    ]
