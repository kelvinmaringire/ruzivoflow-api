from django.core.exceptions import ValidationError
from django.db import models

from wagtail.admin.panels import FieldPanel, MultiFieldPanel
from wagtail.api import APIField
from wagtail.fields import StreamField
from wagtail.models import Page

from .stream_serializers import FaqsField, PlanCardsField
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
    currency = models.CharField(max_length=8, default="ZAR")
    currencySymbol = models.CharField(max_length=8, default="R")
    yearlyDiscountPercent = models.PositiveIntegerField(default=33)
    comparisonNote = models.TextField(blank=True, default="")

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
                FieldPanel("currency"),
                FieldPanel("currencySymbol"),
                FieldPanel("yearlyDiscountPercent"),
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
            [FieldPanel("faqs")],
            heading="FAQs",
            classname="collapsed",
            icon="help",
        ),
    ]

    api_fields = [
        APIField("pageTitle"),
        APIField("pageTagline"),
        APIField("pageSubtitle"),
        APIField("currency"),
        APIField("currencySymbol"),
        APIField("yearlyDiscountPercent"),
        APIField("comparisonNote"),
        APIField("plans", serializer=PlanCardsField()),
        APIField("faqs", serializer=FaqsField()),
    ]

    class Meta:
        verbose_name = "Pricing page"
