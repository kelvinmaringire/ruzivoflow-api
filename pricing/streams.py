from wagtail import blocks


ICON_HELP_TEXT = "Material Symbols icon name, e.g. check_circle."


class FeatureItemBlock(blocks.StructBlock):
    text = blocks.CharBlock(max_length=200, required=True)
    included = blocks.BooleanBlock(required=False, default=True)
    icon = blocks.CharBlock(
        max_length=64,
        required=False,
        help_text=f"{ICON_HELP_TEXT} Leave empty to use the page's included/excluded icon.",
    )

    class Meta:
        icon = "tick"
        label = "Feature"


class PlanPriceBlock(blocks.StructBlock):
    monthly = blocks.IntegerBlock(required=False)
    yearly = blocks.IntegerBlock(required=False)

    class Meta:
        icon = "tag"
        label = "Price"


class PlanPriceLabelBlock(blocks.StructBlock):
    monthly = blocks.CharBlock(max_length=64, required=False)
    yearly = blocks.CharBlock(max_length=64, required=False)

    class Meta:
        icon = "tag"
        label = "Price label"


class PlanCtaBlock(blocks.StructBlock):
    label = blocks.CharBlock(max_length=64, required=True)
    kind = blocks.ChoiceBlock(
        choices=[("primary", "Primary"), ("outline", "Outline")],
        default="outline",
    )
    to_name = blocks.CharBlock(
        max_length=64,
        required=False,
        help_text="Frontend route name, e.g. register (maps to cta.to.name).",
    )
    action = blocks.CharBlock(
        max_length=32,
        required=False,
        help_text="Special action such as tawk.",
    )
    message = blocks.TextBlock(required=False, help_text="Prefill message for contact actions.")

    class Meta:
        icon = "link"
        label = "CTA"


class PlanCardBlock(blocks.StructBlock):
    id = blocks.CharBlock(max_length=32, required=True, help_text="Plan id, e.g. starter / pro / enterprise.")
    name = blocks.CharBlock(max_length=64, required=True)
    icon = blocks.CharBlock(
        max_length=64,
        required=False,
        help_text=f"{ICON_HELP_TEXT} Shown above the plan name; leave empty for no icon.",
    )
    badge = blocks.CharBlock(max_length=64, required=False)
    highlighted = blocks.BooleanBlock(required=False, default=False)
    description = blocks.TextBlock(required=True)
    price = PlanPriceBlock(required=False)
    priceLabel = PlanPriceLabelBlock(required=False)
    cta = PlanCtaBlock(required=True)
    features = blocks.ListBlock(FeatureItemBlock(), default=[])

    class Meta:
        icon = "group"
        label = "Plan card"


class FaqBlock(blocks.StructBlock):
    id = blocks.CharBlock(max_length=64, required=True)
    question = blocks.CharBlock(max_length=200, required=True)
    answer = blocks.TextBlock(required=True)
    icon = blocks.CharBlock(max_length=64, required=False, help_text=ICON_HELP_TEXT)

    class Meta:
        icon = "help"
        label = "FAQ"


class CtaButtonBlock(blocks.StructBlock):
    label = blocks.CharBlock(max_length=64, required=True)
    icon = blocks.CharBlock(max_length=64, required=False, help_text=ICON_HELP_TEXT)
    href = blocks.CharBlock(
        required=True,
        help_text="In-app path such as /auth/register, or a full URL for an external site.",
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
