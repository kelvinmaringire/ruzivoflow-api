"""
Coverage for the three file-reader nodes: Read CSV, Read JSON, Read Excel.

They share one shape — load an uploaded Wagtail document into a DataFrame,
write it back out as Parquet for downstream nodes, and return a preview. The
part worth guarding is the Parquet document's identity: it is titled after the
node, and re-running a node must replace that one document rather than pile up
a new one on every run.
"""
import io
import json
import tempfile

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import TestCase, override_settings
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file
from wagtail.models import Collection

from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.data.read_csv import read_csv
from node_editor.utils.data.read_excel import read_excel
from node_editor.utils.data.read_json import read_json


MEDIA_ROOT = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class ReaderTestCase(TestCase):
    """Scaffolding shared by the three readers."""

    def setUp(self):
        self.user = User.objects.create_user(username="reader", password="pass12345")
        self.icon = Image.objects.create(
            title="Icon", file=get_test_image_file(filename="icon.jpg"),
        )
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-database", header_class="bg-data",
        )
        self.node_type = Node.objects.create(
            name="Reader", category=self.category, html_id="read_csv",
            type="data", icon=self.icon, order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Reader",
            original_id="read_csv",
            name="Reader",
            html_id="reader1",
            type="data",
            icon=self.icon,
        )

    def upload(self, name, payload):
        return Document.objects.create(title=name, file=ContentFile(payload, name=name))

    def form_data(self, document, **extra):
        return {"file_id": document.id, "node_item_id": self.node_item.id, **extra}

    def parquet_documents(self):
        return Document.objects.filter(title=self.node_item.html_id)


class ReadCsvTests(ReaderTestCase):
    def setUp(self):
        super().setUp()
        self.document = self.upload("data.csv", b"region,revenue\nUS,10\nEU,20\n")

    def test_the_rows_and_columns_are_reported(self):
        result = read_csv(self.form_data(self.document))

        self.assertEqual(result["stats"]["rows"], 2)
        self.assertEqual(result["stats"]["columns"], 2)
        self.assertEqual(result["stats"]["column_names"], ["region", "revenue"])

    def test_a_parquet_document_is_written_for_downstream_nodes(self):
        result = read_csv(self.form_data(self.document))

        parquet = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(parquet.title, self.node_item.html_id)
        self.assertEqual(parquet.collection.name, "Parquet")

    def test_the_parquet_round_trips_the_data(self):
        result = read_csv(self.form_data(self.document))

        parquet = Document.objects.get(id=result["parquet_file_id"])
        with parquet.file.open("rb") as handle:
            df = pd.read_parquet(io.BytesIO(handle.read()))

        self.assertEqual(list(df["region"]), ["US", "EU"])

    def test_re_running_the_node_reuses_its_document(self):
        """Otherwise every run would leave another Parquet file behind."""
        first = read_csv(self.form_data(self.document))
        second = read_csv(self.form_data(self.document))

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])
        self.assertEqual(self.parquet_documents().count(), 1)

    def test_re_running_after_the_source_changed_replaces_the_contents(self):
        read_csv(self.form_data(self.document))
        changed = self.upload("data.csv", b"region,revenue\nAF,1\n")

        result = read_csv(self.form_data(changed))

        self.assertEqual(result["stats"]["rows"], 1)

    def test_a_preview_figure_is_returned_under_both_keys(self):
        result = read_csv(self.form_data(self.document))

        self.assertIsNotNone(result["plotly_figure"])
        self.assertEqual(result["figure"], result["plotly_figure"])
        self.assertEqual(result["max_rows"], result["preview_max_rows"])

    def test_a_column_mixing_numbers_and_markers_still_loads(self):
        """low_memory=False settles on one dtype per column; the chunked default
        produced object columns pyarrow then refused to write."""
        rows = b"".join(b"%d,1\n" % i for i in range(2000))
        document = self.upload("mixed.csv", b"n,keep\n" + rows + b"na,1\n")

        result = read_csv(self.form_data(document))

        self.assertEqual(result["stats"]["rows"], 2001)

    def test_an_unknown_document_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "Document with id"):
            read_csv({"file_id": 999999, "node_item_id": self.node_item.id})

    def test_an_unknown_node_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "NodeItem with id"):
            read_csv({"file_id": self.document.id, "node_item_id": 999999})

    def test_a_file_that_is_not_csv_at_all_is_reported(self):
        document = self.upload("data.csv", b"")

        with self.assertRaises((ValueError, RuntimeError)):
            read_csv(self.form_data(document))


class ReadJsonTests(ReaderTestCase):
    def setUp(self):
        super().setUp()
        self.payload = json.dumps([
            {"region": "US", "revenue": 10},
            {"region": "EU", "revenue": 20},
        ]).encode("utf-8")
        self.document = self.upload("data.json", self.payload)

    def test_records_become_rows(self):
        result = read_json(self.form_data(self.document))

        self.assertEqual(result["stats"]["rows"], 2)
        self.assertEqual(sorted(result["stats"]["column_names"]), ["region", "revenue"])

    def test_a_parquet_document_is_written(self):
        result = read_json(self.form_data(self.document))

        parquet = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(parquet.title, self.node_item.html_id)

    def test_re_running_the_node_reuses_its_document(self):
        read_json(self.form_data(self.document))
        read_json(self.form_data(self.document))

        self.assertEqual(self.parquet_documents().count(), 1)

    def test_an_object_of_columns_is_accepted_too(self):
        document = self.upload(
            "cols.json", json.dumps({"region": ["US"], "revenue": [10]}).encode("utf-8"),
        )

        result = read_json(self.form_data(document))

        self.assertEqual(result["stats"]["rows"], 1)

    def test_an_object_with_uneven_lists_becomes_one_row(self):
        payload = {
            "description": "full pipeline",
            "form_files": {},
            "upstream_response_data": {"status": 200},
            "setup_steps": [{"step": 1}, {"step": 2}],
            "notes": ["one"],
        }
        document = self.upload("mixed.json", json.dumps(payload).encode("utf-8"))

        result = read_json(self.form_data(document))

        self.assertEqual(result["stats"]["rows"], 1)
        self.assertIn("upstream_response_data.status", result["stats"]["column_names"])
        self.assertIn("setup_steps", result["stats"]["column_names"])

    def test_a_column_mixing_numbers_and_text_still_loads(self):
        document = self.upload(
            "mixed_types.json",
            json.dumps([{"a": 1}, {"a": "x"}, {"a": None}]).encode("utf-8"),
        )

        result = read_json(self.form_data(document))

        parquet = Document.objects.get(id=result["parquet_file_id"])
        with parquet.file.open("rb") as handle:
            df = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertEqual(list(df["a"][:2]), ["1", "x"])
        self.assertTrue(pd.isna(df["a"][2]))

    def test_malformed_json_is_reported_as_such(self):
        document = self.upload("bad.json", b"{oops}")

        with self.assertRaisesRegex(ValueError, "not a valid JSON"):
            read_json(self.form_data(document))

    def test_an_unknown_document_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "Document with id"):
            read_json({"file_id": 999999, "node_item_id": self.node_item.id})

    def test_an_unknown_node_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "NodeItem with id"):
            read_json({"file_id": self.document.id, "node_item_id": 999999})


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class ReadExcelTests(ReaderTestCase):
    def setUp(self):
        super().setUp()
        self.document = self.upload("book.xlsx", self.workbook())

    @staticmethod
    def workbook(sheets=None):
        sheets = sheets or {
            "Sales": pd.DataFrame({"region": ["US", "EU"], "revenue": [10, 20]}),
            "Notes": pd.DataFrame({"note": ["hello"]}),
        }
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name, index=False)
        buffer.seek(0)
        return buffer.read()

    def test_the_first_sheet_is_read_by_default(self):
        result = read_excel(self.form_data(self.document))

        self.assertEqual(result["sheet_name"], "Sales")
        self.assertEqual(result["stats"]["rows"], 2)

    def test_every_sheet_is_listed_for_the_picker(self):
        result = read_excel(self.form_data(self.document))

        self.assertEqual(result["sheet_names"], ["Sales", "Notes"])

    def test_a_requested_sheet_is_honoured(self):
        result = read_excel(self.form_data(self.document, sheet_name="Notes"))

        self.assertEqual(result["sheet_name"], "Notes")
        self.assertEqual(result["stats"]["column_names"], ["note"])

    def test_a_sheet_that_is_not_in_the_workbook_falls_back_to_the_first(self):
        """The saved sheet name can outlive the workbook it was chosen from."""
        result = read_excel(self.form_data(self.document, sheet_name="Gone"))

        self.assertEqual(result["sheet_name"], "Sales")

    def read_parquet(self, result):
        parquet = Document.objects.get(id=result["parquet_file_id"])
        with parquet.file.open("rb") as handle:
            return pd.read_parquet(io.BytesIO(handle.read()))

    def test_columns_keep_their_types(self):
        df = self.read_parquet(read_excel(self.form_data(self.document)))

        self.assertEqual(list(df["revenue"]), [10, 20])
        self.assertTrue(pd.api.types.is_integer_dtype(df["revenue"]))
        self.assertEqual(list(df["region"]), ["US", "EU"])

    def test_a_column_mixing_numbers_and_text_becomes_text(self):
        """Excel columns mix types freely; pyarrow would reject such a column."""
        document = self.upload("mixed.xlsx", self.workbook({
            "Sheet": pd.DataFrame({"score": [10, "pending", 7.5], "when": pd.to_datetime(["2026-01-02"] * 3)}),
        }))

        df = self.read_parquet(read_excel(self.form_data(document)))

        self.assertEqual(list(df["score"]), ["10", "pending", "7.5"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["when"]))

    def test_re_running_the_node_reuses_its_document(self):
        read_excel(self.form_data(self.document))
        read_excel(self.form_data(self.document))

        self.assertEqual(self.parquet_documents().count(), 1)

    def test_an_unknown_document_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "Document with id"):
            read_excel({"file_id": 999999, "node_item_id": self.node_item.id})

    def test_an_unknown_node_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "NodeItem with id"):
            read_excel({"file_id": self.document.id, "node_item_id": 999999})

    def test_a_file_that_is_not_a_workbook_is_reported(self):
        document = self.upload("book.xlsx", b"not really a workbook")

        with self.assertRaises((ValueError, RuntimeError)):
            read_excel(self.form_data(document))


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class ReaderParquetCollectionTests(ReaderTestCase):
    def test_the_parquet_collection_is_created_once_and_reused(self):
        csv_doc = self.upload("data.csv", b"a\n1\n")

        read_csv(self.form_data(csv_doc))
        read_csv(self.form_data(csv_doc))

        self.assertEqual(Collection.objects.filter(name="Parquet").count(), 1)

    def test_the_collection_is_created_as_a_real_node_in_the_tree(self):
        """Nothing seeds this collection, so the first node to run creates it —
        and Collection is a treebeard MP_Node, so it has to be added under the
        root. Creating it through the plain manager leaves path/depth null and
        the insert fails."""
        self.assertFalse(Collection.objects.filter(name="Parquet").exists())

        read_csv(self.form_data(self.upload("data.csv", b"a\n1\n")))

        collection = Collection.objects.get(name="Parquet")
        self.assertTrue(collection.path)
        self.assertGreater(collection.depth, 1)
        self.assertEqual(collection.get_parent(), Collection.get_first_root_node())

    def test_two_nodes_get_their_own_documents(self):
        other_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Reader",
            original_id="read_csv",
            name="Reader 2",
            html_id="reader2",
            type="data",
            icon=self.icon,
        )
        csv_doc = self.upload("data.csv", b"a\n1\n")

        first = read_csv(self.form_data(csv_doc))
        second = read_csv({"file_id": csv_doc.id, "node_item_id": other_item.id})

        self.assertNotEqual(first["parquet_file_id"], second["parquet_file_id"])
