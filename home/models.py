from wagtail.models import Page
from wagtail.fields import StreamField
from wagtail.api import APIField
from wagtail.admin.panels import FieldPanel, MultiFieldPanel

from .streams import HeroBlock, LegalBlock
from .serializers import HeroBlockField, LegalBlockField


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

    content_panels = Page.content_panels + [
        MultiFieldPanel([
            FieldPanel("hero"),
        ], heading="Hero Options", classname="collapsed", icon="desktop"),
        MultiFieldPanel([
            FieldPanel("legal"),
        ], heading="Legal", classname="collapsed", icon="doc-full"),
    ]

    api_fields = [
        APIField("hero", serializer=HeroBlockField()),
        APIField("legal", serializer=LegalBlockField()),
    ]
