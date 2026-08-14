"""
Create the Send Mail palette row.

Nodes shown in the editor's library are ``node_editor.Node`` rows in the
database, not code — a new handler is invisible until one exists. Every other
node's row was added by hand in the Wagtail admin, which is fine for a one-off
but leaves no record of what a correct row looks like; this makes the Send Mail
one reproducible across the dev, staging and production databases.

    python manage.py create_send_mail_node

Idempotent: re-running updates the existing row rather than adding a second.
The icon is left unset unless ``--icon-id`` names an uploaded Wagtail image —
Node.icon is nullable, and inventing an image here would put a placeholder in
the library that someone then has to find and replace. Set it in the admin (or
pass the id) once the real icon is uploaded.
"""
from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from node_editor.models import Node, NodeCategory

HTML_ID = "send_mail"
NAME = "Send Mail"
CATEGORY_NAME = "Miscellaneous"


class Command(BaseCommand):
    help = "Create or update the Send Mail node's library row."

    def add_arguments(self, parser):
        parser.add_argument(
            "--icon-id",
            type=int,
            default=None,
            help="Wagtail Image id to use as the library icon.",
        )
        parser.add_argument(
            "--order",
            type=int,
            default=None,
            help="Position in the Miscellaneous category. Defaults to last.",
        )

    @transaction.atomic
    def handle(self, *args, **options):
        category = NodeCategory.objects.filter(name=CATEGORY_NAME).first()
        if category is None:
            raise CommandError(
                f'No "{CATEGORY_NAME}" node category exists. Create it in the Wagtail '
                "admin first — this command will not invent one, because the category "
                "carries the library's styling."
            )

        order = options["order"]
        if order is None:
            last = Node.objects.filter(category=category).order_by("-order").first()
            order = (last.order + 1) if last else 1

        icon = None
        if options["icon_id"] is not None:
            from wagtail.images.models import Image

            icon = Image.objects.filter(id=options["icon_id"]).first()
            if icon is None:
                raise CommandError(f'No Wagtail image with id {options["icon_id"]}.')

        node, created = Node.objects.update_or_create(
            html_id=HTML_ID,
            defaults={
                "name": NAME,
                "category": category,
                "type": "misc",
                "order": order,
                "show": True,
                **({"icon": icon} if icon is not None else {}),
            },
        )

        verb = "Created" if created else "Updated"
        self.stdout.write(
            self.style.SUCCESS(f'{verb} the "{NAME}" node (html_id={HTML_ID}, order={order}).')
        )
        if node.icon_id is None:
            self.stdout.write(
                self.style.WARNING(
                    "No icon set — upload one in the Wagtail admin and re-run with "
                    "--icon-id, or set it directly on the node."
                )
            )
