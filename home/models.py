from wagtail.models import Page
from wagtail.fields import StreamField
from wagtail.api import APIField
from wagtail.admin.panels import FieldPanel, MultiFieldPanel

from .streams import (
    AudienceBlock,
    CapabilityBlock,
    CtaBlock,
    HeroBlock,
    HowItWorksStepBlock,
    LegalBlock,
    PopularNodeBlock,
    ShowcaseBlock,
)
from .serializers import (
    AudiencesField,
    CapabilitiesField,
    CtaField,
    HeroBlockField,
    HowItWorksField,
    LegalBlockField,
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

    audiences = StreamField(
        [("audience", AudienceBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    capabilities = StreamField(
        [("capability", CapabilityBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    howItWorks = StreamField(
        [("step", HowItWorksStepBlock())],
        use_json_field=True,
        blank=True,
        null=True,
        collapsed=True,
    )

    popularNodes = StreamField(
        [("node", PopularNodeBlock())],
        use_json_field=True,
        blank=True,
        null=True,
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

    cta = StreamField(
        [("cta", CtaBlock())],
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
            FieldPanel("cta"),
        ], heading="Call To Action", classname="collapsed", icon="link"),
        MultiFieldPanel([
            FieldPanel("legal"),
        ], heading="Legal", classname="collapsed", icon="doc-full"),
    ]

    api_fields = [
        APIField("hero", serializer=HeroBlockField()),
        APIField("audiences", serializer=AudiencesField()),
        APIField("capabilities", serializer=CapabilitiesField()),
        APIField("howItWorks", serializer=HowItWorksField()),
        APIField("popularNodes", serializer=PopularNodesField()),
        APIField("showcase", serializer=ShowcaseField()),
        APIField("cta", serializer=CtaField()),
        APIField("legal", serializer=LegalBlockField()),
    ]
