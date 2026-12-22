from wagtail import blocks


ICON_HELP_TEXT = "Material Symbols icon name, e.g. check_circle."


class ServiceCardBlock(blocks.StructBlock):
    """One service category: what it is, plus the concrete things we build in it.

    `bullets` is a plain list of strings rather than a StructBlock — a bullet
    carries one line of text and nothing else, and a StructBlock here would nest
    three levels of editor chrome around a single text input.
    """

    icon = blocks.CharBlock(
        max_length=64,
        required=False,
        default="language",
        help_text=ICON_HELP_TEXT,
    )
    title = blocks.CharBlock(max_length=120, required=True, default="Web Development")
    description = blocks.TextBlock(
        required=False,
        default=(
            "We design and build modern, scalable, and high-performance web applications. "
            "From business websites and dashboards to complex SaaS platforms, we create "
            "solutions tailored to your needs."
        ),
    )
    bulletsTitle = blocks.CharBlock(
        max_length=64,
        required=False,
        default="What we build",
        help_text="Heading above the list, e.g. What we build. The colon is added by the site.",
    )
    bullets = blocks.ListBlock(blocks.CharBlock(max_length=120), default=[])

    class Meta:
        icon = "cog"
        label = "Service"


class AiServiceBlock(blocks.StructBlock):
    """One AI service, explained for a non-technical reader."""

    icon = blocks.CharBlock(max_length=64, required=False, default="smart_toy", help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=120, required=True)
    term = blocks.CharBlock(
        max_length=80,
        required=False,
        help_text="The technical name, e.g. RAG, shown as a small label.",
    )
    description = blocks.TextBlock(required=False, help_text="Plain-language explanation.")
    example = blocks.CharBlock(max_length=220, required=False, help_text="An everyday example.")

    class Meta:
        icon = "cog"
        label = "AI service"


class AiPillarBlock(blocks.StructBlock):
    """An outcome (AI that knows / acts / is reliable) and the services behind it."""

    icon = blocks.CharBlock(max_length=64, required=False, default="psychology", help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=80, required=True)
    summary = blocks.CharBlock(max_length=220, required=False)
    services = blocks.ListBlock(AiServiceBlock(), default=[])

    class Meta:
        icon = "folder-open-inverse"
        label = "Pillar"


class AiStepBlock(blocks.StructBlock):
    icon = blocks.CharBlock(max_length=64, required=False, default="check_circle", help_text=ICON_HELP_TEXT)
    title = blocks.CharBlock(max_length=64, required=True)
    text = blocks.CharBlock(max_length=220, required=False)

    class Meta:
        icon = "order"
        label = "Step"


class HostingFeatureBlock(blocks.StructBlock):
    icon = blocks.CharBlock(
        max_length=64,
        required=False,
        help_text=f"{ICON_HELP_TEXT} Leave empty to use the section's default icon.",
    )
    text = blocks.CharBlock(max_length=120, required=True, default="Docker container deployment")

    class Meta:
        icon = "tick"
        label = "Hosting feature"


class HostingCtaButtonBlock(blocks.StructBlock):
    """Closing button on the hosting section.

    Deliberately not pricing.streams.CtaButtonBlock: that block has no
    chat action and requires an href, so it cannot express the default
    "talk to us" button. Keeping it local also stops an edit to pricing's
    block from emitting an AlterField in this app's migrations.
    """

    label = blocks.CharBlock(max_length=64, required=True, default="Talk to us about hosting")
    icon = blocks.CharBlock(max_length=64, required=False, default="chat", help_text=ICON_HELP_TEXT)
    action = blocks.ChoiceBlock(
        choices=[("link", "Open a link"), ("tawk", "Open the chat widget")],
        default="tawk",
    )
    href = blocks.CharBlock(
        required=False,
        help_text=(
            "In-app path such as /pricing, or a full URL for an external site. "
            "Ignored when the action opens the chat widget — leave it set when the "
            "action is a link, or the button renders with nowhere to go."
        ),
    )
    message = blocks.CharBlock(
        max_length=200,
        required=False,
        help_text="Prefills the chat when the action opens the chat widget.",
    )
    kind = blocks.ChoiceBlock(
        choices=[("primary", "Primary"), ("accent", "Accent"), ("outline", "Outline")],
        default="primary",
    )
    audience = blocks.ChoiceBlock(
        choices=[
            ("all", "Everyone"),
            ("anonymous", "Signed-out visitors"),
            ("authenticated", "Signed-in visitors"),
        ],
        default="all",
        help_text="Who sees this button.",
    )

    class Meta:
        icon = "link"
        label = "Button"
