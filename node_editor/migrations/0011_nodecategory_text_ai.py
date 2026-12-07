"""Give the node categories an explicit order and add "Text AI" to it.

Ordering
--------
Until now the library rendered categories by primary key, so position was a
side effect of creation order and a new category could only ever land last.
"Text AI" has to sit between Machine Learning and Miscellaneous, so the four
existing rows get explicit values here. They are spaced ten apart to leave
room for the next insertion.

Colour
------
The header classes were a deliberate ramp down Quasar's blue-grey scale -
7, 8, 9, 10 - darkening as you scroll the library. That ramp ends at 10:
`blue-grey-11` and up are NOT darker, they restart at the light end of the
palette (#cfd8dc), so a fifth category cannot simply be appended to it.

Fitting five categories into the ramp therefore means starting one step
higher, at 6, and shifting the others down. That keeps the gradient intact
and still lands Miscellaneous on the darkest shade, at the cost of every
existing header moving one step lighter.
"""
from django.db import migrations


# (name, order, header_class) in display order. `blue-grey-6` through
# `blue-grey-10` are the five darkest consecutive shades Quasar offers.
CATEGORY_LAYOUT = [
    ("Data", 10, "bg-blue-grey-6"),
    ("Visualization", 20, "bg-blue-grey-7"),
    ("Machine Learning", 30, "bg-blue-grey-8"),
    ("Text AI", 40, "bg-blue-grey-9"),
    ("Miscellaneous", 50, "bg-blue-grey-10"),
]

# What the four original rows looked like, so the migration can be undone.
PREVIOUS_HEADER_CLASSES = {
    "Data": "bg-blue-grey-7",
    "Visualization": "bg-blue-grey-8",
    "Machine Learning": "bg-blue-grey-9",
    "Miscellaneous": "bg-blue-grey-10",
}

TEXT_AI = {
    # `psychology` (a brain) already stands for Machine Learning, so Text AI
    # needs a different mark. `text_format` names the thing these nodes work
    # on rather than the technique, which is how the other four read too
    # (`insights`, `bar_chart`, ...).
    "icon": "text_format",
    "description": "Language model nodes: generate, summarise and classify text.",
}


def apply_layout(apps, schema_editor):
    NodeCategory = apps.get_model("node_editor", "NodeCategory")

    for name, order, header_class in CATEGORY_LAYOUT:
        defaults = {"order": order, "header_class": header_class}
        if name == "Text AI":
            defaults.update(TEXT_AI)
        # A fresh database has no rows at all, and an existing one has the four
        # originals - update_or_create covers both without a separate branch.
        NodeCategory.objects.update_or_create(name=name, defaults=defaults)


def revert_layout(apps, schema_editor):
    NodeCategory = apps.get_model("node_editor", "NodeCategory")

    # Only remove Text AI if nothing is filed under it; deleting a category
    # would take its nodes' category reference with it (SET_NULL), and losing
    # that silently on a rollback is worse than leaving an empty category.
    text_ai = NodeCategory.objects.filter(name="Text AI").first()
    if text_ai is not None and not text_ai.node_set.exists():
        text_ai.delete()

    for name, header_class in PREVIOUS_HEADER_CLASSES.items():
        NodeCategory.objects.filter(name=name).update(order=0, header_class=header_class)


class Migration(migrations.Migration):

    dependencies = [
        ("node_editor", "0010_alter_nodecategory_options_nodecategory_order"),
    ]

    operations = [
        migrations.RunPython(apply_layout, revert_layout),
    ]
