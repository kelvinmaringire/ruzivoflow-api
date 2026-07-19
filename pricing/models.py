from django.core.exceptions import ValidationError
from django.db import models

from wagtail.admin.panels import FieldPanel, MultiFieldPanel
from wagtail.api import APIField
from wagtail.fields import StreamField
from wagtail.images.models import Image
from wagtail.models import Page

from .stream_serializers import FaqsField, HeroImageField, PlanCardsField
from .streams import FaqBlock, PlanCardBlock


STARTER_DISABLED_NODE_HTML_IDS = [
    "python_code",
    "rest_api",
    "fuzzy_join",
    "save_code",
    "scheduler",
]


class Plan(models.Model):
    """Assignable app tiers (Starter / Pro). Marketing Enterprise lives only on PricingPage."""

    slug = models.SlugField(max_length=32, unique=True)
    name = models.CharField(max_length=64)
    is_default = models.BooleanField(
        default=False,
        help_text="Exactly one plan should be the default for new users.",
    )
    max_workflows = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Null means unlimited workflows.",
    )
    ai_assistant_enabled = models.BooleanField(default=False)
    disabled_node_html_ids = models.JSONField(
        default=list,
        blank=True,
        help_text='Node catalog html_id values gated for this plan, e.g. ["python_code"].',
    )

    class Meta:
        ordering = ["id"]

    def __str__(self):
        return self.name

    def clean(self):
        super().clean()
        if self.is_default:
            qs = Plan.objects.filter(is_default=True)
            if self.pk:
                qs = qs.exclude(pk=self.pk)
            if qs.exists():
                raise ValidationError({"is_default": "Only one plan can be the default."})

    def save(self, *args, **kwargs):
        if self.is_default:
            Plan.objects.filter(is_default=True).exclude(pk=self.pk).update(is_default=False)
        super().save(*args, **kwargs)


class PricingPage(Page):
    pageTitle = models.CharField(max_length=120, default="Pricing")
    pageTagline = models.CharField(max_length=200, blank=True, default="")
    pageSubtitle = models.TextField(blank=True, default="")
    heroImage = models.ForeignKey(
        Image,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
        help_text="Illustration shown beside the hero copy.",
    )
    currency = models.CharField(max_length=8, default="ZAR")
    currencySymbol = models.CharField(max_length=8, default="R")
    yearlyDiscountPercent = models.PositiveIntegerField(
        default=33,
        help_text=(
            "Auto-calculated on save from the highlighted plan's monthly vs. "
            "yearly price — not directly editable."
        ),
    )
    comparisonNote = models.TextField(blank=True, default="")
    faqsTitle = models.CharField(max_length=120, blank=True, default="Frequently asked questions")
    bottomCtaTitle = models.CharField(max_length=120, blank=True, default="Ready to build a workflow?")
    bottomCtaText = models.TextField(
        blank=True,
        default=(
            "Open the node editor, connect Read → Transform → Chart → Export, "
            "and ship results without writing boilerplate."
        ),
    )

    plans = StreamField(
        [("plan", PlanCardBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )
    faqs = StreamField(
        [("faq", FaqBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    content_panels = Page.content_panels + [
        MultiFieldPanel(
            [
                FieldPanel("pageTitle"),
                FieldPanel("pageTagline"),
                FieldPanel("pageSubtitle"),
                FieldPanel("heroImage"),
                FieldPanel("currency"),
                FieldPanel("currencySymbol"),
                FieldPanel("yearlyDiscountPercent", read_only=True),
                FieldPanel("comparisonNote"),
            ],
            heading="Page chrome",
            classname="collapsed",
        ),
        MultiFieldPanel(
            [FieldPanel("plans")],
            heading="Plans",
            classname="collapsed",
            icon="group",
        ),
        MultiFieldPanel(
            [FieldPanel("faqsTitle"), FieldPanel("faqs")],
            heading="FAQs",
            classname="collapsed",
            icon="help",
        ),
        MultiFieldPanel(
            [FieldPanel("bottomCtaTitle"), FieldPanel("bottomCtaText")],
            heading="Bottom CTA",
            classname="collapsed",
            icon="link",
        ),
    ]

    api_fields = [
        APIField("pageTitle"),
        APIField("pageTagline"),
        APIField("pageSubtitle"),
        APIField("heroImage", serializer=HeroImageField()),
        APIField("currency"),
        APIField("currencySymbol"),
        APIField("yearlyDiscountPercent"),
        APIField("comparisonNote"),
        APIField("plans", serializer=PlanCardsField()),
        APIField("faqsTitle"),
        APIField("faqs", serializer=FaqsField()),
        APIField("bottomCtaTitle"),
        APIField("bottomCtaText"),
    ]

    class Meta:
        verbose_name = "Pricing page"

    def _compute_yearly_discount_percent(self):
        """Derive the yearly-billing discount from the highlighted plan's pricing."""
        candidates = []
        for item in self.plans or []:
            block = getattr(item, "value", None)
            if not isinstance(block, dict):
                continue
            price = block.get("price") or {}
            monthly = price.get("monthly")
            yearly = price.get("yearly")
            if (
                isinstance(monthly, (int, float)) and not isinstance(monthly, bool)
                and monthly > 0
                and isinstance(yearly, (int, float)) and not isinstance(yearly, bool)
                and yearly >= 0
            ):
                candidates.append((bool(block.get("highlighted")), monthly, yearly))

        if not candidates:
            return self.yearlyDiscountPercent

        candidates.sort(key=lambda c: not c[0])
        _, monthly, yearly = candidates[0]
        return round((1 - (yearly / monthly)) * 100)

    def save(self, *args, **kwargs):
        self.yearlyDiscountPercent = self._compute_yearly_discount_percent()
        super().save(*args, **kwargs)
