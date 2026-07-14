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
