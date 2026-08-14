from datetime import date

from django.db import models

from wagtail.models import Page
from wagtail.fields import StreamField
from wagtail.api import APIField
from wagtail.admin.panels import FieldPanel, MultiFieldPanel
from wagtail.contrib.settings.models import BaseGenericSetting, register_setting

from .streams import (
    AiSectionBlock,
    AudienceSectionBlock,
    CapabilitiesSectionBlock,
    DownloadSectionBlock,
    EcosystemAppBlock,
    FooterLinkBlock,
    HeroBlock,
    HowItWorksSectionBlock,
    LegalBlock,
    PainPointsSectionBlock,
    PopularNodesSectionBlock,
    ShowcaseBlock,
    SocialLinkBlock,
)
from .serializers import (
    AiField,
    AudiencesField,
    CapabilitiesField,
    DownloadField,
    HeroBlockField,
    HowItWorksField,
    LegalBlockField,
    PainPointsField,
    PopularNodesField,
    ShowcaseField,
)


class HomePage(Page):
    hero = StreamField(
        [("hero", HeroBlock())],
        use_json_field=True,
        blank=False,
        null=True,
        max_num=1,
        collapsed=True,
    )

    legal = StreamField(
        [("legal", LegalBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    painPoints = StreamField(
        [("section", PainPointsSectionBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    audiences = StreamField(
        [("section", AudienceSectionBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    capabilities = StreamField(
        [("section", CapabilitiesSectionBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    howItWorks = StreamField(
        [("section", HowItWorksSectionBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    popularNodes = StreamField(
        [("section", PopularNodesSectionBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    showcase = StreamField(
        [("showcase", ShowcaseBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    ai = StreamField(
        [("section", AiSectionBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    download = StreamField(
        [("section", DownloadSectionBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        max_num=1,
        collapsed=True,
    )

    content_panels = Page.content_panels + [
        MultiFieldPanel([
            FieldPanel("hero"),
        ], heading="Hero Options", classname="collapsed", icon="desktop"),
        MultiFieldPanel([
            FieldPanel("painPoints"),
        ], heading="Manual work today", classname="collapsed", icon="warning"),
        MultiFieldPanel([
            FieldPanel("audiences"),
        ], heading="Audiences", classname="collapsed", icon="group"),
        MultiFieldPanel([
            FieldPanel("capabilities"),
        ], heading="Capabilities", classname="collapsed", icon="cogs"),
        MultiFieldPanel([
            FieldPanel("howItWorks"),
        ], heading="How It Works", classname="collapsed", icon="order"),
        MultiFieldPanel([
            FieldPanel("popularNodes"),
        ], heading="Popular Nodes", classname="collapsed", icon="thumbtack"),
        MultiFieldPanel([
            FieldPanel("showcase"),
        ], heading="Showcase", classname="collapsed", icon="image"),
        MultiFieldPanel([
            FieldPanel("ai"),
        ], heading="AI Assistant", classname="collapsed", icon="code"),
        MultiFieldPanel([
            FieldPanel("download"),
        ], heading="Desktop Download", classname="collapsed", icon="download"),
        MultiFieldPanel([
            FieldPanel("legal"),
        ], heading="Legal", classname="collapsed", icon="doc-full"),
    ]

    api_fields = [
        APIField("hero", serializer=HeroBlockField()),
        APIField("painPoints", serializer=PainPointsField()),
        APIField("audiences", serializer=AudiencesField()),
        APIField("capabilities", serializer=CapabilitiesField()),
        APIField("howItWorks", serializer=HowItWorksField()),
        APIField("popularNodes", serializer=PopularNodesField()),
        APIField("showcase", serializer=ShowcaseField()),
        APIField("ai", serializer=AiField()),
        APIField("download", serializer=DownloadField()),
        APIField("legal", serializer=LegalBlockField()),
    ]


@register_setting(icon="list-ul")
class FooterSettings(BaseGenericSetting):
    """Site-wide footer: brand, contact details, link columns, and the apps strip.

    The footer renders on every public page, so it lives in settings rather than
    on HomePage. Served to the SPA by `/api/home/footer/`.
    """

    class Meta:
        verbose_name = "Footer"

    brand = models.CharField(max_length=100, default="Ruzivoflow")
    tagline = models.CharField(
        max_length=255,
        blank=True,
        default="Visual node editor for data workflows — drag, connect, and run.",
    )
    copyright_year = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Leave empty to always show the current year.",
    )
    copyright_suffix = models.CharField(max_length=255, blank=True, default="All rights reserved.")

    site_links_heading = models.CharField(max_length=100, blank=True, default="Site")
    site_links = StreamField(
        [("link", FooterLinkBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    contact_heading = models.CharField(max_length=100, blank=True, default="Contact")
    contact_email = models.EmailField(blank=True, default="ruzivoflow@gmail.com")
    contact_phone = models.CharField(max_length=50, blank=True, default="065 826 1000")
    contact_phone_href = models.CharField(max_length=50, blank=True, default="tel:+27658261000")
    contact_address = models.CharField(
        max_length=255,
        blank=True,
        default="Beach Club, Hermanus, Western Cape, South Africa",
    )
    contact_maps_url = models.URLField(
        max_length=500,
        blank=True,
        help_text="Leave empty to link to a Google Maps search for the address.",
    )
    contact_chat_label = models.CharField(max_length=100, blank=True, default="Leave us a message")
    contact_chat_url = models.URLField(max_length=500, blank=True)

    social_links = StreamField(
        [("social", SocialLinkBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    ecosystem_heading = models.CharField(max_length=100, blank=True, default="Also from us")
    ecosystem_apps = StreamField(
        [("app", EcosystemAppBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
        help_text="Leave empty to keep the built-in apps strip.",
    )

    panels = [
        MultiFieldPanel([
            FieldPanel("brand"),
            FieldPanel("tagline"),
            FieldPanel("copyright_year"),
            FieldPanel("copyright_suffix"),
        ], heading="Brand"),
        MultiFieldPanel([
            FieldPanel("site_links_heading"),
            FieldPanel("site_links"),
        ], heading="Site links"),
        MultiFieldPanel([
            FieldPanel("contact_heading"),
            FieldPanel("contact_email"),
            FieldPanel("contact_phone"),
            FieldPanel("contact_phone_href"),
            FieldPanel("contact_address"),
            FieldPanel("contact_maps_url"),
            FieldPanel("contact_chat_label"),
            FieldPanel("contact_chat_url"),
        ], heading="Contact"),
        FieldPanel("social_links"),
        MultiFieldPanel([
            FieldPanel("ecosystem_heading"),
            FieldPanel("ecosystem_apps"),
        ], heading="Also from us"),
    ]

    @property
    def copyright_line(self):
        year = self.copyright_year or date.today().year
        return " ".join(part for part in (f"© {year} {self.brand}.", self.copyright_suffix) if part)
