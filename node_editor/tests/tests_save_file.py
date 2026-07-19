"""
Regression coverage for: deleting a Save File node_item (or its workflow) must never
delete a document the user uploaded — even when the export's chosen file name
collides with an already-uploaded document's title. See save_file._resolve_existing_document
and document_artifacts._OUTPUT_DOCUMENT_ID_KEYS / artifact_titles_for_node.
"""
import io
from unittest.mock import patch

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import TestCase
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file
from wagtail.models import Collection

from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.data.save_file import _resolve_existing_document, save_file
from node_editor.utils.document_artifacts import delete_node_item_artifacts


def _parquet_document(title, df):
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False, engine="pyarrow")
    buffer.seek(0)
    return Document.objects.create(
        title=title, file=ContentFile(buffer.read(), name=f"{title}.parquet")
    )


class SaveFileTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="saver", password="pass")
        icon_file = get_test_image_file(filename="icon.jpg")
        self.icon_image = Image.objects.create(title="Icon", file=icon_file)
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-file", header_class="bg-data"
        )
        self.reader_node_type = Node.objects.create(
            name="Read CSV", category=self.category, html_id="read_csv",
            type="data", icon=self.icon_image, order=1,
        )
        self.save_node_type = Node.objects.create(
            name="Save File", category=self.category, html_id="save_file",
            type="data", icon=self.icon_image, order=2,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")

        # A real Wagtail collection created the supported (treebeard) way, rather than
        # assuming a specific pk exists — the app hardcodes DATA_DOCUMENTS_COLLECTION_ID=4
        # in production, but tests patch that constant to point at this collection instead.
        root = Collection.get_first_root_node()
        self.collection = root.add_child(name="Test Documents")

        self.reader_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.reader_node_type,
            original_name="Read CSV",
            original_id="read_csv",
            name="Read CSV",
            html_id="reader1",
            type="data",
            icon=self.icon_image,
        )
        df = pd.DataFrame({"region": ["North", "South"], "signups": [10, 20]})
        self.parquet_doc = _parquet_document("reader1", df)
        self.reader_item.response_data = {"parquet_file_id": self.parquet_doc.id}
        self.reader_item.save(update_fields=["response_data"])

        self.save_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.save_node_type,
            parent=self.reader_item,
            original_name="Save File",
            original_id="save_file",
            name="Save File",
            html_id="saver1",
            type="data",
            icon=self.icon_image,
        )

    def _run_save_file(self, *, file_name):
        form_data = {
            "node_item_id": self.save_item.id,
            "format": "csv",
            "file_name": file_name,
        }
        with patch(
            "node_editor.utils.data.save_file.DATA_DOCUMENTS_COLLECTION_ID",
            self.collection.id,
        ):
            result = save_file(form_data)
        # Mirror what run_workflow/runner.py does with a handler's return value.
        self.save_item.response_data = result
        self.save_item.save(update_fields=["response_data"])
        return result

    # --- _resolve_existing_document: must never match by title alone ---

    def test_resolve_existing_document_ignores_title_collision(self):
        uploaded = Document.objects.create(
            title="signups", file=ContentFile(b"a,b\n1,2", name="signups.csv"),
            collection=self.collection,
        )
        # save_item has no file_id recorded yet — a naive title-based lookup would
        # have matched `uploaded` purely because the title happens to coincide.
        self.assertIsNone(_resolve_existing_document(self.save_item, self.collection))
        self.assertTrue(Document.objects.filter(pk=uploaded.pk).exists())

    def test_resolve_existing_document_reuses_own_prior_export(self):
        own_doc = Document.objects.create(
            title="saver1", file=ContentFile(b"a,b\n1,2", name="saver1.csv"),
            collection=self.collection,
        )
        self.save_item.response_data = {"file_id": own_doc.id}
        self.save_item.save(update_fields=["response_data"])

        found = _resolve_existing_document(self.save_item, self.collection)
        self.assertEqual(found.pk, own_doc.pk)

    # --- save_file(): must not adopt/overwrite an already-uploaded document ---

    def test_save_file_does_not_overwrite_document_with_colliding_title(self):
        original_bytes = b"region,signups\nNorth,999\n"
        uploaded = Document.objects.create(
            title="signups",
            file=ContentFile(original_bytes, name="signups.csv"),
            collection=self.collection,
        )

        result = self._run_save_file(file_name="signups")

        self.assertNotEqual(result["file_id"], uploaded.id)
        uploaded.refresh_from_db()
        with uploaded.file.open("rb") as f:
            self.assertEqual(f.read(), original_bytes)

    # --- deletion must never remove the export or anything it collided with ---

    def test_deleting_save_file_node_keeps_its_export(self):
        result = self._run_save_file(file_name="signups_export")
        exported_id = result["file_id"]
        self.assertTrue(Document.objects.filter(pk=exported_id).exists())

        self.save_item.delete()

        self.assertTrue(Document.objects.filter(pk=exported_id).exists())

    def test_deleting_save_file_node_keeps_colliding_uploaded_document(self):
        original_bytes = b"region,signups\nNorth,999\n"
        uploaded = Document.objects.create(
            title="signups",
            file=ContentFile(original_bytes, name="signups.csv"),
            collection=self.collection,
        )
        self._run_save_file(file_name="signups")

        self.save_item.delete()

        self.assertTrue(Document.objects.filter(pk=uploaded.pk).exists())

    def test_deleting_workflow_keeps_save_file_export(self):
        result = self._run_save_file(file_name="signups_export")
        exported_id = result["file_id"]

        self.workflow.delete()

        self.assertTrue(Document.objects.filter(pk=exported_id).exists())

    def test_delete_node_item_artifacts_does_not_touch_save_file_output(self):
        result = self._run_save_file(file_name="signups_export")
        exported_id = result["file_id"]

        removed = delete_node_item_artifacts(self.save_item)

        self.assertEqual(removed, 0)
        self.assertTrue(Document.objects.filter(pk=exported_id).exists())
