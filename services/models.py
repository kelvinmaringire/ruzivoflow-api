from django.db import models

from wagtail.admin.panels import FieldPanel, MultiFieldPanel
from wagtail import blocks
from wagtail.api import APIField
from wagtail.fields import StreamField
from wagtail.images.models import Image
from wagtail.models import Page

from .serializers import (
    HostingCtaButtonsField,
    HostingFeaturesField,
    PageImageField,
    ServiceCardsField,
)
from .streams import (
    AiPillarBlock,
    AiStepBlock,
    HostingCtaButtonBlock,
    HostingFeatureBlock,
    ServiceCardBlock,
)


IMAGE_ALT_HELP_TEXT = (
    "Describes the illustration for screen readers. Leave empty if it is decorative."
)


class ServicesPage(Page):
    """The company's service catalogue — AI engineering, six categories and hosting.

    Every field carries its live copy as a default so the page reads correctly
    the moment it is created; nothing about this page is hardcoded in the SPA.
    """

    heroEyebrow = models.CharField(max_length=64, blank=True, default="What we do")
    pageTitle = models.CharField(max_length=120, default="Services")
    pageTagline = models.CharField(
        max_length=200,
        blank=True,
        default="Software built around how your business actually works.",
    )
    pageSubtitle = models.TextField(
        blank=True,
        default=(
            "From web and mobile applications to data, machine learning and the "
            "infrastructure that runs it all — we design, build and deploy the software "
            "your business needs."
        ),
    )
    heroImage = models.ForeignKey(
        Image,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
        help_text="Illustration shown beside the hero copy.",
    )
    heroImageAlt = models.CharField(max_length=200, blank=True, default="", help_text=IMAGE_ALT_HELP_TEXT)

    # AI engineering section, shown between the hero and the service cards.
    # Its copy is seeded from defaults.py by migration 0004.
    aiEyebrow = models.CharField(max_length=64, blank=True, default="")
    aiTitle = models.CharField(max_length=160, blank=True, default="")
    aiTagline = models.CharField(max_length=200, blank=True, default="")
    aiBody = models.TextField(blank=True, default="")
    aiImage = models.ForeignKey(
        Image,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
        help_text="Illustration shown beside the AI engineering introduction.",
    )
    aiImageAlt = models.CharField(max_length=200, blank=True, default="", help_text=IMAGE_ALT_HELP_TEXT)
    aiPillars = StreamField(
        [("pillar", AiPillarBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )
    aiStepsTitle = models.CharField(max_length=120, blank=True, default="")
    aiStepsSubtitle = models.TextField(blank=True, default="")
    aiStepsImage = models.ForeignKey(
        Image,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
        help_text="Illustration shown beside the AI project steps.",
    )
    aiStepsImageAlt = models.CharField(max_length=200, blank=True, default="", help_text=IMAGE_ALT_HELP_TEXT)
    aiSteps = StreamField(
        [("step", AiStepBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )
    aiToolsTitle = models.CharField(max_length=120, blank=True, default="")
    aiTools = StreamField(
        [("tool", blocks.CharBlock(max_length=40))],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )
    aiClosingTitle = models.CharField(max_length=120, blank=True, default="")
    aiClosingLine = models.CharField(max_length=220, blank=True, default="")
    aiCtaButtons = StreamField(
        [("button", HostingCtaButtonBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    servicesTitle = models.CharField(max_length=120, blank=True, default="What we build")
    servicesSubtitle = models.TextField(
        blank=True,
        default=(
            "Six practices, one team. Most projects use more than one of them — we "
            "scope the work around the outcome, not the job title."
        ),
    )
    servicesImage = models.ForeignKey(
        Image,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
        help_text="Illustration shown beside the services heading.",
    )
    servicesImageAlt = models.CharField(max_length=200, blank=True, default="", help_text=IMAGE_ALT_HELP_TEXT)

    hostingEyebrow = models.CharField(max_length=64, blank=True, default="Hosting")
    hostingTitle = models.CharField(
        max_length=160,
        blank=True,
        default="Docker-Based Application Hosting",
    )
    hostingTagline = models.CharField(
        max_length=200,
        blank=True,
        default="Deploy Anything. Run Anywhere.",
    )
    hostingBody = models.TextField(
        blank=True,
        default=(
            "We provide modern Docker-based hosting for web applications, APIs, backend "
            "services, and custom software. Every application runs in its own isolated "
            "container environment, giving you greater flexibility, security, and control. "
            "Whether your application is built with Django, Node.js, Laravel, Python, Go, "
            "or another technology, we can containerise and deploy it."
        ),
    )
    hostingImage = models.ForeignKey(
        Image,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
        help_text="Illustration shown beside the hosting copy.",
    )
    hostingImageAlt = models.CharField(max_length=200, blank=True, default="", help_text=IMAGE_ALT_HELP_TEXT)
    hostingFeaturesTitle = models.CharField(
        max_length=120,
        blank=True,
        default="Hosting features",
    )
    hostingFeatureIcon = models.CharField(
        max_length=64,
        blank=True,
        default="check_circle",
        help_text="Material Symbols icon used for hosting features that do not set their own.",
    )
    hostingClosingLine = models.CharField(
        max_length=200,
        blank=True,
        default="Bring your application. We'll handle the infrastructure.",
    )

    services = StreamField(
        [("service", ServiceCardBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )
    hostingFeatures = StreamField(
        [("feature", HostingFeatureBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )
    hostingCtaButtons = StreamField(
        [("button", HostingCtaButtonBlock())],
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
                FieldPanel("aiEyebrow"),
                FieldPanel("aiTitle"),
                FieldPanel("aiTagline"),
                FieldPanel("aiBody"),
                FieldPanel("aiImage"),
                FieldPanel("aiImageAlt"),
                FieldPanel("aiPillars"),
            ],
            heading="AI engineering",
            classname="collapsed",
            icon="cogs",
        ),
        MultiFieldPanel(
            [
                FieldPanel("aiStepsTitle"),
                FieldPanel("aiStepsSubtitle"),
                FieldPanel("aiStepsImage"),
                FieldPanel("aiStepsImageAlt"),
                FieldPanel("aiSteps"),
                FieldPanel("aiToolsTitle"),
                FieldPanel("aiTools"),
            ],
            heading="AI engineering steps and tools",
            classname="collapsed",
            icon="list-ol",
        ),
        MultiFieldPanel(
            [
                FieldPanel("aiClosingTitle"),
                FieldPanel("aiClosingLine"),
                FieldPanel("aiCtaButtons"),
            ],
            heading="AI engineering call to action",
            classname="collapsed",
            icon="link",
        ),
        MultiFieldPanel(
            [
                FieldPanel("servicesTitle"),
                FieldPanel("servicesSubtitle"),
                FieldPanel("servicesImage"),
                FieldPanel("servicesImageAlt"),
                FieldPanel("services"),
            ],
            heading="Services",
            classname="collapsed",
            icon="cog",
        ),
        MultiFieldPanel(
            [
                FieldPanel("hostingEyebrow"),
                FieldPanel("hostingTitle"),
                FieldPanel("hostingTagline"),
                FieldPanel("hostingBody"),
                FieldPanel("hostingImage"),
                FieldPanel("hostingImageAlt"),
            ],
            heading="Docker hosting",
            classname="collapsed",
            icon="media",
        ),
        MultiFieldPanel(
            [
                FieldPanel("hostingFeaturesTitle"),
                FieldPanel("hostingFeatureIcon"),
                FieldPanel("hostingFeatures"),
            ],
            heading="Hosting features",
            classname="collapsed",
            icon="tick",
        ),
        MultiFieldPanel(
            [
                FieldPanel("hostingClosingLine"),
                FieldPanel("hostingCtaButtons"),
            ],
            heading="Hosting call to action",
            classname="collapsed",
            icon="link",
        ),
    ]

    api_fields = [
        APIField("heroEyebrow"),
        APIField("pageTitle"),
        APIField("pageTagline"),
        APIField("pageSubtitle"),
        APIField("heroImage", serializer=PageImageField()),
        APIField("heroImageAlt"),
        APIField("aiEyebrow"),
        APIField("aiTitle"),
        APIField("aiTagline"),
        APIField("aiBody"),
        APIField("aiImage", serializer=PageImageField()),
        APIField("aiImageAlt"),
        APIField("aiPillars"),
        APIField("aiStepsTitle"),
        APIField("aiStepsSubtitle"),
        APIField("aiStepsImage", serializer=PageImageField()),
        APIField("aiStepsImageAlt"),
        APIField("aiSteps"),
        APIField("aiToolsTitle"),
        APIField("aiTools"),
        APIField("aiClosingTitle"),
        APIField("aiClosingLine"),
        APIField("aiCtaButtons", serializer=HostingCtaButtonsField()),
        APIField("servicesTitle"),
        APIField("servicesSubtitle"),
        APIField("servicesImage", serializer=PageImageField()),
        APIField("servicesImageAlt"),
        APIField("services", serializer=ServiceCardsField()),
        APIField("hostingEyebrow"),
        APIField("hostingTitle"),
        APIField("hostingTagline"),
        APIField("hostingBody"),
        APIField("hostingImage", serializer=PageImageField()),
        APIField("hostingImageAlt"),
        APIField("hostingFeaturesTitle"),
        APIField("hostingFeatureIcon"),
        APIField("hostingFeatures", serializer=HostingFeaturesField()),
        APIField("hostingClosingLine"),
        APIField("hostingCtaButtons", serializer=HostingCtaButtonsField()),
    ]

    class Meta:
        verbose_name = "Services page"
