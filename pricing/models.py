from django.contrib.auth.models import User
from django.core.exceptions import ValidationError
from django.db import models

from wagtail.admin.panels import FieldPanel, MultiFieldPanel
from wagtail.api import APIField
from wagtail.contrib.settings.models import BaseGenericSetting, register_setting
from wagtail.fields import StreamField
from wagtail.images.models import Image
from wagtail.models import Page

from .stream_serializers import CtaButtonsField, FaqsField, HeroImageField, PlanCardsField
from .streams import CtaButtonBlock, FaqBlock, PlanCardBlock


STARTER_DISABLED_NODE_HTML_IDS = [
    "python_code",
    "rest_api",
    "fuzzy_join",
    "save_code",
    "scheduler",
    # Send Mail is gated for a different reason than the rest of this list.
    # Every send goes out through one shared Google account, which has a
    # per-day recipient cap — so free-tier volume is not just a cost, it is a
    # cap that one abusive workflow can exhaust for every paying customer, and
    # a reputation the whole domain shares. Per-plan overrides live in Wagtail
    # (Plan.disabled_node_html_ids); this constant is only the fallback.
    "send_mail",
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
    currency = models.CharField(
        max_length=3,
        default="ZAR",
        help_text="ISO 4217 currency code used when charging for this plan.",
    )
    price_monthly_cents = models.PositiveIntegerField(
        default=0,
        help_text="Price in minor units (cents) for monthly billing. 0 = free.",
    )
    price_yearly_cents = models.PositiveIntegerField(
        default=0,
        help_text="Price in minor units (cents) charged once per year. 0 = free.",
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

    def price_cents_for_cycle(self, cycle: str) -> int:
        return self.price_yearly_cents if cycle == "yearly" else self.price_monthly_cents


class PricingPage(Page):
    heroEyebrow = models.CharField(max_length=64, blank=True, default="Plans")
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
    heroImageAlt = models.CharField(
        max_length=200,
        blank=True,
        default="",
        help_text="Describes the illustration for screen readers. Leave empty if it is decorative.",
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

    billingMonthlyLabel = models.CharField(max_length=64, blank=True, default="Monthly")
    billingYearlyLabel = models.CharField(max_length=64, blank=True, default="Yearly")
    billingSaveLabel = models.CharField(
        max_length=64,
        blank=True,
        default="Save {percent}%",
        help_text="{percent} is replaced with the discount worked out from the highlighted plan.",
    )
    billingNote = models.TextField(
        blank=True,
        default="Indicative pricing while we grow — Ruzivoflow is free to use right now.",
    )
    monthlyPeriodLabel = models.CharField(
        max_length=64,
        blank=True,
        default="month",
        help_text="Follows the price on monthly billing, e.g. R300 / month.",
    )
    yearlyPeriodLabel = models.CharField(
        max_length=64,
        blank=True,
        default="mo, billed yearly",
        help_text="Follows the price on yearly billing, e.g. R200 / mo, billed yearly.",
    )
    freePriceLabel = models.CharField(
        max_length=64,
        blank=True,
        default="Free",
        help_text="Shown instead of a price when a plan costs 0 and has no price label.",
    )
    contactPriceLabel = models.CharField(
        max_length=64,
        blank=True,
        default="Contact us",
        help_text="Shown instead of a price when a plan has no price and no price label.",
    )
    featureIncludedIcon = models.CharField(
        max_length=64,
        blank=True,
        default="check_circle",
        help_text="Material Symbols icon for features a plan includes.",
    )
    featureExcludedIcon = models.CharField(
        max_length=64,
        blank=True,
        default="remove_circle_outline",
        help_text="Material Symbols icon for features a plan leaves out.",
    )

    faqsTitle = models.CharField(max_length=120, blank=True, default="Questions businesses ask us")
    bottomCtaTitle = models.CharField(
        max_length=120,
        blank=True,
        default="Automate your first report this week",
    )
    bottomCtaText = models.TextField(
        blank=True,
        default=(
            "Bring the spreadsheet your team rebuilds every week. Build the process "
            "once, then let it run."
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
    bottomCtaButtons = StreamField(
        [("button", CtaButtonBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    content_panels = Page.content_panels + [
        MultiFieldPanel(
            [
                FieldPanel("heroEyebrow"),
                FieldPanel("pageTitle"),
                FieldPanel("pageTagline"),
                FieldPanel("pageSubtitle"),
                FieldPanel("heroImage"),
                FieldPanel("heroImageAlt"),
            ],
            heading="Hero",
            classname="collapsed",
            icon="desktop",
        ),
        MultiFieldPanel(
            [
                FieldPanel("billingMonthlyLabel"),
                FieldPanel("billingYearlyLabel"),
                FieldPanel("billingSaveLabel"),
                FieldPanel("billingNote"),
                FieldPanel("currency"),
                FieldPanel("currencySymbol"),
                FieldPanel("yearlyDiscountPercent", read_only=True),
            ],
            heading="Billing toggle",
            classname="collapsed",
            icon="date",
        ),
        MultiFieldPanel(
            [
                FieldPanel("plans"),
                FieldPanel("monthlyPeriodLabel"),
                FieldPanel("yearlyPeriodLabel"),
                FieldPanel("freePriceLabel"),
                FieldPanel("contactPriceLabel"),
                FieldPanel("featureIncludedIcon"),
                FieldPanel("featureExcludedIcon"),
                FieldPanel("comparisonNote"),
            ],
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
            [
                FieldPanel("bottomCtaTitle"),
                FieldPanel("bottomCtaText"),
                FieldPanel("bottomCtaButtons"),
            ],
            heading="Bottom CTA",
            classname="collapsed",
            icon="link",
        ),
    ]

    api_fields = [
        APIField("heroEyebrow"),
        APIField("pageTitle"),
        APIField("pageTagline"),
        APIField("pageSubtitle"),
        APIField("heroImage", serializer=HeroImageField()),
        APIField("heroImageAlt"),
        APIField("currency"),
        APIField("currencySymbol"),
        APIField("yearlyDiscountPercent"),
        APIField("comparisonNote"),
        APIField("billingMonthlyLabel"),
        APIField("billingYearlyLabel"),
        APIField("billingSaveLabel"),
        APIField("billingNote"),
        APIField("monthlyPeriodLabel"),
        APIField("yearlyPeriodLabel"),
        APIField("freePriceLabel"),
        APIField("contactPriceLabel"),
        APIField("featureIncludedIcon"),
        APIField("featureExcludedIcon"),
        APIField("plans", serializer=PlanCardsField()),
        APIField("faqsTitle"),
        APIField("faqs", serializer=FaqsField()),
        APIField("bottomCtaTitle"),
        APIField("bottomCtaText"),
        APIField("bottomCtaButtons", serializer=CtaButtonsField()),
    ]

    class Meta:
        verbose_name = "Pricing page"

    @property
    def yearly_save_hint(self):
        """Discount badge copy with {percent} filled in; empty when there is nothing to advertise."""
        if not self.yearlyDiscountPercent:
            return ""
        return self.billingSaveLabel.replace("{percent}", str(self.yearlyDiscountPercent))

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


class Subscription(models.Model):
    """Current billing state for a user — one row per user, updated in place."""

    class Status(models.TextChoices):
        ACTIVE = "active", "Active"
        PAST_DUE = "past_due", "Past due"
        EXPIRED = "expired", "Expired"

    class Cycle(models.TextChoices):
        MONTHLY = "monthly", "Monthly"
        YEARLY = "yearly", "Yearly"

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="subscription")
    plan = models.ForeignKey(Plan, on_delete=models.PROTECT, related_name="subscriptions")
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.ACTIVE)
    billing_cycle = models.CharField(max_length=8, choices=Cycle.choices, default=Cycle.MONTHLY)
    gateway = models.CharField(
        max_length=32,
        blank=True,
        default="",
        help_text='Gateway slug that funds the current period, e.g. "paystack". Blank for free plans.',
    )
    current_period_start = models.DateTimeField(null=True, blank=True)
    current_period_end = models.DateTimeField(
        null=True,
        blank=True,
        help_text="Null means the subscription never expires (e.g. free Starter).",
    )
    auto_renew = models.BooleanField(
        default=False,
        help_text="Only meaningful for automatic gateways (Paystack) — user opted in at checkout.",
    )
    gateway_customer_code = models.CharField(max_length=64, blank=True, default="")
    gateway_authorization_code = models.CharField(
        max_length=64,
        blank=True,
        default="",
        help_text="Paystack authorization code reused for auto-renewal charges.",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user} — {self.plan} ({self.status})"


class PaymentTransaction(models.Model):
    """Append-only payment ledger — also serves as the user's invoice history."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        AWAITING_VERIFICATION = "awaiting_verification", "Awaiting verification"
        SUCCESS = "success", "Success"
        FAILED = "failed", "Failed"

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="payment_transactions")
    plan = models.ForeignKey(Plan, on_delete=models.PROTECT, related_name="+")
    billing_cycle = models.CharField(max_length=8, choices=Subscription.Cycle.choices)
    gateway = models.CharField(max_length=32, help_text='"paystack", "bank_transfer", or "cash".')
    reference = models.CharField(max_length=100, unique=True)
    amount_cents = models.PositiveIntegerField()
    currency = models.CharField(max_length=3, default="ZAR")
    status = models.CharField(max_length=24, choices=Status.choices, default=Status.PENDING)
    auto_renew_opt_in = models.BooleanField(default=False)
    raw_gateway_payload = models.JSONField(default=dict, blank=True)
    proof_of_payment = models.FileField(
        upload_to="pricing/proof_of_payment/%Y/%m/",
        null=True,
        blank=True,
        help_text="Uploaded by the user for bank transfer / cash payments awaiting verification.",
    )
    verified_by = models.ForeignKey(
        User,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="verified_transactions",
    )
    verified_at = models.DateTimeField(null=True, blank=True)
    notes = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.reference} ({self.gateway}, {self.status})"


class UsageRecord(models.Model):
    """One row per LLM call, capturing token consumption for the Usage dashboard page."""

    class Kind(models.TextChoices):
        AI_ASSISTANT = "ai_assistant", "AI assistant"
        REPORT = "report", "Report node"

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="usage_records")
    workflow = models.ForeignKey(
        "node_editor.Workflow",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="+",
    )
    kind = models.CharField(max_length=32, choices=Kind.choices, default=Kind.AI_ASSISTANT)
    prompt_tokens = models.PositiveIntegerField(default=0)
    completion_tokens = models.PositiveIntegerField(default=0)
    total_tokens = models.PositiveIntegerField(default=0)
    model_name = models.CharField(max_length=64, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["user", "created_at"])]

    def __str__(self):
        return f"{self.user} — {self.total_tokens} tokens ({self.kind})"


@register_setting(icon="cog")
class PaymentSettings(BaseGenericSetting):
    """Site-wide, admin-togglable payment method configuration."""

    class Meta:
        verbose_name = "Payment settings"

    paystack_enabled = models.BooleanField(default=True)
    bank_transfer_enabled = models.BooleanField(default=True)
    cash_enabled = models.BooleanField(
        default=False,
        help_text="Cash is manually validated for users without bank access — leave off unless needed.",
    )

    bank_name = models.CharField(max_length=100, default="Bank Zero")
    bank_branch_code = models.CharField(max_length=20, default="435000")
    bank_account_number = models.CharField(max_length=34, default="70052879388")
    bank_account_reference_note = models.CharField(
        max_length=255,
        default="Use your account email or username as the payment reference.",
    )
    cash_instructions = models.TextField(
        blank=True,
        default="Contact support to arrange a cash payment.",
    )

    panels = [
        MultiFieldPanel(
            [
                FieldPanel("paystack_enabled"),
                FieldPanel("bank_transfer_enabled"),
                FieldPanel("cash_enabled"),
            ],
            heading="Enabled payment methods",
        ),
        MultiFieldPanel(
            [
                FieldPanel("bank_name"),
                FieldPanel("bank_branch_code"),
                FieldPanel("bank_account_number"),
                FieldPanel("bank_account_reference_note"),
            ],
            heading="Bank transfer details (South Africa)",
        ),
        FieldPanel("cash_instructions"),
    ]
