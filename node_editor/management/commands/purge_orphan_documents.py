from django.core.management.base import BaseCommand

from node_editor.utils.document_artifacts import purge_orphan_artifact_documents


class Command(BaseCommand):
    help = (
        "Delete Wagtail documents in Parquet/Models/Editor/CodeExports collections "
        "not referenced by any NodeItem."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="List orphans without deleting.",
        )

    def handle(self, *args, **options):
        result = purge_orphan_artifact_documents(dry_run=options["dry_run"])
        if result["dry_run"]:
            self.stdout.write(f"Would delete {result['orphan_count']} orphan document(s).")
            for title in result.get("orphan_titles", []):
                self.stdout.write(f"  - {title}")
        else:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Deleted {result['deleted']} orphan document(s) "
                    f"(found {result['orphan_count']})."
                )
            )
