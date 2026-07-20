from wagtail import blocks
from wagtail.images.blocks import ImageChooserBlock


FULL_RICH_TEXT_FEATURES = [
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "bold",
    "italic",
    "strikethrough",
    "superscript",
    "subscript",
    "ol",
    "ul",
    "hr",
    "blockquote",
    "code",
    "link",
    "document-link",
    "image",
    "embed",
]


class HeroBlock(blocks.StructBlock):
    heroTitle = blocks.CharBlock(max_length=100, required=True)
    heroTagline = blocks.CharBlock(max_length=100, required=True)
    heroSubtitle = blocks.RichTextBlock(required=True, features=FULL_RICH_TEXT_FEATURES)
    heroImage = ImageChooserBlock(required=True)
    heroOutlineButtonTitle = blocks.CharBlock(max_length=100, required=True)
    heroOutlineButtonHref = blocks.CharBlock(required=True)
    heroFlatButtonTitle = blocks.CharBlock(max_length=100, required=True)
    heroFlatButtonHref = blocks.CharBlock(required=True)

    class Meta:
        icon = "desktop"
        label = "Hero"


class LegalBlock(blocks.StructBlock):
    privacy_policy = blocks.RichTextBlock(required=False, features=FULL_RICH_TEXT_FEATURES)
    terms_of_service = blocks.RichTextBlock(required=False, features=FULL_RICH_TEXT_FEATURES)

    class Meta:
        icon = "doc-full"
        label = "Legal"


class AudienceBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text="Material Symbols icon name, e.g. code.")
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "group"
        label = "Audience"


class CapabilityBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text="Material Symbols icon name, e.g. cloud_download.")
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "cogs"
        label = "Capability"


class HowItWorksStepBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text="Material Symbols icon name, e.g. file_upload.")
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "order"
        label = "Step"


class PopularNodeBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text="Material Symbols icon name, e.g. description.")
    title = blocks.CharBlock(max_length=100, required=True)
    category = blocks.CharBlock(max_length=100, required=True)

    class Meta:
        icon = "thumbtack"
        label = "Node"


class ShowcaseBlock(blocks.StructBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False)
    title = blocks.CharBlock(max_length=150, required=True)
    description = blocks.TextBlock(required=True)
    bullets = blocks.ListBlock(blocks.CharBlock(max_length=200), default=[])

    class Meta:
        icon = "image"
        label = "Showcase"


class CtaBlock(blocks.StructBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False)
    title = blocks.CharBlock(max_length=150, required=True)
    description = blocks.TextBlock(required=True)
    primaryLabel = blocks.CharBlock(max_length=100, required=True)
    primaryHref = blocks.CharBlock(required=True)
    secondaryLabel = blocks.CharBlock(max_length=100, required=False)
    secondaryHref = blocks.CharBlock(required=False)

    class Meta:
        icon = "link"
        label = "CTA"
