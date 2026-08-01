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

ICON_HELP_TEXT = "Material Symbols icon name, e.g. code."
SECTION_IMAGE_HELP_TEXT = "Section artwork. Leave empty to keep the built-in illustration."


class HeroBlock(blocks.StructBlock):
    heroTitle = blocks.CharBlock(max_length=100, required=True)
    heroTagline = blocks.CharBlock(max_length=100, required=True)
    heroSubtitle = blocks.RichTextBlock(required=True, features=FULL_RICH_TEXT_FEATURES)
    heroImage = ImageChooserBlock(required=True)
    heroOutlineButtonTitle = blocks.CharBlock(max_length=100, required=True, default="Try Ruzivoflow")
    heroOutlineButtonHref = blocks.CharBlock(
        required=True,
        default="/auth/login",
        help_text="Where visitors who are not signed in go, e.g. /auth/login.",
    )
    heroOutlineButtonAuthenticatedHref = blocks.CharBlock(
        required=True,
        default="/dashboard/editor",
        help_text="Where signed-in visitors go instead, e.g. /dashboard/editor.",
    )
    heroOutlineButtonIcon = blocks.CharBlock(max_length=64, required=False, help_text=ICON_HELP_TEXT)
    heroFlatButtonTitle = blocks.CharBlock(max_length=100, required=True, default="Read the Docs")
    heroFlatButtonHref = blocks.CharBlock(
        required=True,
        default="/documentation#getting-started/introduction",
    )
    heroFlatButtonIcon = blocks.CharBlock(
        max_length=64,
        required=False,
        default="arrow_forward",
        help_text=ICON_HELP_TEXT,
    )

    class Meta:
        icon = "desktop"
        label = "Hero"


class LegalBlock(blocks.StructBlock):
    privacy_policy = blocks.RichTextBlock(required=False, features=FULL_RICH_TEXT_FEATURES)
    terms_of_service = blocks.RichTextBlock(required=False, features=FULL_RICH_TEXT_FEATURES)

    class Meta:
        icon = "doc-full"
        label = "Legal"


class SectionBlock(blocks.StructBlock):
    """Heading and artwork shared by every landing-page section.

    Subclasses re-declare the copy defaults for their own section and add an
    `items` list of whatever that section repeats.
    """

    eyebrow = blocks.CharBlock(max_length=100, required=False)
    title = blocks.CharBlock(max_length=150, required=True)
    subtitle = blocks.TextBlock(required=False)
    image = ImageChooserBlock(required=False, help_text=SECTION_IMAGE_HELP_TEXT)


class AudienceBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "user"
        label = "Audience"


class AudienceSectionBlock(SectionBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="Who it's for")
    title = blocks.CharBlock(max_length=150, required=True, default="Who uses RuzivoFlow?")
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "From first-time analysts to seasoned engineers, "
            "RuzivoFlow adapts to how you work."
        ),
    )
    items = blocks.ListBlock(AudienceBlock())

    class Meta:
        icon = "group"
        label = "Audiences"


class CapabilityBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "cog"
        label = "Capability"


class CapabilitiesSectionBlock(SectionBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="What you can do")
    title = blocks.CharBlock(max_length=150, required=True, default="Key capabilities")
    subtitle = blocks.TextBlock(
        required=False,
        default="Everything you need to move data from raw to ready, in one canvas.",
    )
    items = blocks.ListBlock(CapabilityBlock())

    class Meta:
        icon = "cogs"
        label = "Capabilities"


class HowItWorksStepBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "order"
        label = "Step"


class HowItWorksSectionBlock(SectionBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="The workflow")
    title = blocks.CharBlock(max_length=150, required=True, default="How it works")
    subtitle = blocks.TextBlock(
        required=False,
        default="Five steps take you from raw data to a finished result.",
    )
    items = blocks.ListBlock(HowItWorksStepBlock())

    class Meta:
        icon = "order"
        label = "How It Works"


class PopularNodeBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    category = blocks.CharBlock(max_length=100, required=True)

    class Meta:
        icon = "thumbtack"
        label = "Node"


class PopularNodesSectionBlock(SectionBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="The node library")
    title = blocks.CharBlock(max_length=150, required=True, default="Popular nodes")
    subtitle = blocks.TextBlock(
        required=False,
        default="A taste of the building blocks in the library — connect them to build anything.",
    )
    items = blocks.ListBlock(PopularNodeBlock())

    class Meta:
        icon = "thumbtack"
        label = "Popular Nodes"


class ShowcaseBlock(blocks.StructBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="Node Editor")
    title = blocks.CharBlock(max_length=150, required=True)
    description = blocks.TextBlock(required=True)
    image = ImageChooserBlock(required=False, help_text=SECTION_IMAGE_HELP_TEXT)
    imageAlt = blocks.CharBlock(max_length=200, required=False, help_text="Screenshot description for screen readers.")
    bullets = blocks.ListBlock(blocks.CharBlock(max_length=200), default=[])
    bulletIcon = blocks.CharBlock(
        max_length=64,
        required=False,
        default="check_circle",
        help_text=ICON_HELP_TEXT,
    )
    badgeLabel = blocks.CharBlock(max_length=100, required=False, default="Live canvas")

    class Meta:
        icon = "image"
        label = "Showcase"


class AiFeatureBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)
    linkLabel = blocks.CharBlock(max_length=100, required=False, default="See how it works")
    linkHref = blocks.CharBlock(
        required=False,
        help_text="In-app path such as /documentation#ai-assistant/build-with-ai.",
    )

    class Meta:
        icon = "snippet"
        label = "AI feature"


class AiSectionBlock(SectionBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="AI assistant")
    title = blocks.CharBlock(max_length=150, required=True, default="Describe it. Ruzivoflow builds it.")
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "Attach your data, say what you want in plain language, and the assistant "
            "plans the workflow and drops the nodes onto the canvas — then writes the "
            "Python for you when a step needs custom logic."
        ),
    )
    items = blocks.ListBlock(AiFeatureBlock())

    class Meta:
        icon = "code"
        label = "AI Assistant"


class FooterLinkBlock(blocks.StructBlock):
    label = blocks.CharBlock(max_length=100, required=True)
    href = blocks.CharBlock(
        required=True,
        help_text="In-app path such as /pricing, or a full URL for an external site.",
    )

    class Meta:
        icon = "link"
        label = "Link"


class SocialLinkBlock(blocks.StructBlock):
    name = blocks.CharBlock(max_length=50, required=True)
    url = blocks.URLBlock(required=True)
    icon = blocks.ChoiceBlock(
        choices=[("linkedin", "LinkedIn"), ("youtube", "YouTube"), ("facebook", "Facebook")],
        required=True,
        help_text="Only these networks have an icon drawn in the site footer.",
    )

    class Meta:
        icon = "site"
        label = "Social link"


class EcosystemAppBlock(blocks.StructBlock):
    name = blocks.CharBlock(max_length=100, required=True)
    logo = ImageChooserBlock(required=False)
    platformLabel = blocks.CharBlock(max_length=100, required=False)
    tagline = blocks.CharBlock(max_length=150, required=False)
    description = blocks.TextBlock(required=False)
    websiteUrl = blocks.URLBlock(required=False)
    websiteLabel = blocks.CharBlock(max_length=50, required=False, default="Visit site")
    playStoreUrl = blocks.URLBlock(required=False)
    playStoreLabel = blocks.CharBlock(max_length=100, required=False, default="Google Play")

    class Meta:
        icon = "mobile-alt"
        label = "App"


