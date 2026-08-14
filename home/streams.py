from wagtail import blocks
from wagtail.documents.blocks import DocumentChooserBlock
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
    heroOutlineButtonTitle = blocks.CharBlock(max_length=100, required=True, default="Start free")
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
    heroFlatButtonTitle = blocks.CharBlock(max_length=100, required=True, default="See how it works")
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

    # Third CTA. It scrolls down to the Desktop Download section rather than
    # linking out, so visitors learn there's a Windows build without leaving
    # the page. Hidden automatically when no installer is published.
    heroDesktopButtonTitle = blocks.CharBlock(
        max_length=100,
        required=False,
        default="Get the Windows app",
        help_text="Leave empty to hide the desktop-app button.",
    )
    heroDesktopButtonTarget = blocks.CharBlock(
        max_length=100,
        required=False,
        default="desktop-app",
        help_text="Id of the section to scroll to. Matches the Desktop Download section.",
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


class PainPointBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "warning"
        label = "Manual task"


class PainPointsSectionBlock(SectionBlock):
    """The "does your business do this?" checklist.

    Visitors recognise the manual work before they care what the product is, so
    this section names the chores first and only then says what replaces them —
    hence the closing `note` the other sections have no use for.
    """

    eyebrow = blocks.CharBlock(max_length=100, required=False, default="Sound familiar?")
    title = blocks.CharBlock(
        max_length=150,
        required=True,
        default="Does your business do this every week?",
    )
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "If your team spends hours preparing the same numbers by hand, "
            "that work can be automated."
        ),
    )
    items = blocks.ListBlock(PainPointBlock())
    note = blocks.TextBlock(
        required=False,
        default=(
            "Ruzivoflow turns each of these into a process you build once and re-run "
            "whenever you need it — using the files and systems you already work with."
        ),
        help_text="Closing line under the list. Leave empty to hide it.",
    )

    class Meta:
        icon = "warning"
        label = "Manual work today"


class AudienceBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "user"
        label = "Audience"


class AudienceSectionBlock(SectionBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="Who it's for")
    title = blocks.CharBlock(
        max_length=150,
        required=True,
        default="Built for businesses that have data, but no data team",
    )
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "Ruzivoflow fits the people who already own the reports — and leaves "
            "technical teams room to go further."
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
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="What you can automate")
    title = blocks.CharBlock(
        max_length=150,
        required=True,
        default="The work your team does by hand, done for you",
    )
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "From the file sitting on someone's desktop to the report in a "
            "manager's inbox."
        ),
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
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="How it works")
    title = blocks.CharBlock(max_length=150, required=True, default="Build it once, then press run")
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "Five steps take you from the file on your desktop to a report in "
            "someone's inbox."
        ),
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
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="The building blocks")
    title = blocks.CharBlock(max_length=150, required=True, default="The steps you'll use most")
    subtitle = blocks.TextBlock(
        required=False,
        default="Each block does one job. Connect them, and the whole process runs itself.",
    )
    items = blocks.ListBlock(PopularNodeBlock())

    class Meta:
        icon = "thumbtack"
        label = "Popular Nodes"


class ShowcaseBlock(blocks.StructBlock):
    eyebrow = blocks.CharBlock(max_length=100, required=False, default="The canvas")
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
    title = blocks.CharBlock(max_length=150, required=True, default="Describe the job. Ruzivoflow builds it.")
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "Attach the data you actually work with and say what you need in plain "
            "English — \"combine these branch files, total sales by month, chart it and "
            "email it to me\". The assistant lays the steps out on the canvas for you to "
            "check and run."
        ),
    )
    items = blocks.ListBlock(AiFeatureBlock())

    class Meta:
        icon = "code"
        label = "AI Assistant"


class DownloadHighlightBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=True, help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=100, required=True)
    description = blocks.TextBlock(required=True)

    class Meta:
        icon = "desktop"
        label = "Highlight"


class DownloadSectionBlock(SectionBlock):
    """Desktop-app download, served from the document library.

    Shipping a new build is a content change, not a deploy: upload the new
    installer to Documents, re-pick it here, and update `version` /
    `releasedOn` / the copy alongside it. The frontend reads the file name and
    size straight off the chosen document, so nothing about the build is
    duplicated in the SPA.
    """

    eyebrow = blocks.CharBlock(max_length=100, required=False, default="Desktop app")
    title = blocks.CharBlock(max_length=150, required=True, default="Ruzivoflow for Windows")
    subtitle = blocks.TextBlock(
        required=False,
        default=(
            "Run the node editor in its own window, with the full canvas width and "
            "native menus. Same account, same workflows — just more room to work."
        ),
    )

    installer = DocumentChooserBlock(
        required=False,
        help_text=(
            "The installer (.exe) from the document library. Upload the new build "
            "there and re-pick it here to publish an update — the file name and "
            "size shown on the site come from this document."
        ),
    )
    fallbackUrl = blocks.URLBlock(
        required=False,
        help_text="Only used when no installer document is chosen, e.g. a GitHub release link.",
    )

    version = blocks.CharBlock(
        max_length=50,
        required=False,
        help_text="Shown next to the download button, e.g. 0.0.1.",
    )
    releasedOn = blocks.DateBlock(required=False, help_text="Shown next to the version.")

    buttonLabel = blocks.CharBlock(max_length=100, required=False, default="Download for Windows")
    buttonIcon = blocks.CharBlock(
        max_length=64,
        required=False,
        default="download",
        help_text=ICON_HELP_TEXT,
    )
    docsLabel = blocks.CharBlock(max_length=100, required=False, default="Setup guide")
    docsHref = blocks.CharBlock(
        required=False,
        default="/documentation#getting-started/introduction",
        help_text="In-app path or full URL for the secondary link. Leave empty to hide it.",
    )

    requirements = blocks.ListBlock(
        blocks.CharBlock(max_length=200),
        default=[
            "Windows 10 or 11, 64-bit",
            "About 300 MB of free disk space",
            "An internet connection — workflows run on Ruzivoflow's servers",
        ],
        help_text="Short 'what you need' lines shown under the download button.",
    )
    note = blocks.TextBlock(
        required=False,
        default=(
            "The installer is not code-signed yet, so Windows may show a "
            "\"Windows protected your PC\" screen. Choose More info, then Run anyway "
            "to continue."
        ),
        help_text="Heads-up shown below the requirements. Clear it once the build is code-signed.",
    )

    items = blocks.ListBlock(DownloadHighlightBlock())

    class Meta:
        icon = "download"
        label = "Desktop Download"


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
        choices=[
            ("linkedin", "LinkedIn"),
            ("youtube", "YouTube"),
            ("facebook", "Facebook"),
            ("x", "X"),
            ("instagram", "Instagram"),
            ("tiktok", "TikTok"),
        ],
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


