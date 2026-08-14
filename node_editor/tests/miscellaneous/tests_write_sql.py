"""
Coverage for the write_sql node: writes the upstream DataFrame into a real
database table and republishes the whole destination table as this node's
Parquet output.

Like tests_read_sql, the target database is the app's own configured Postgres
(docker-compose's `db` service) — the node builds its own SQLAlchemy engine and
commits independently of Django's per-test transaction, so the table it creates
is dropped explicitly in tearDown rather than rolled back.

The upstream frame is patched in at _load_input_dataframe (the shared loader
every input-taking node uses) instead of being staged as a real parent node's
parquet Document: what these tests are about is what reaches the database and
what comes back, not how the input was fetched — tests_python_code_node already
covers that loader.
"""
import shutil
import tempfile
import uuid
from unittest.mock import patch

import pandas as pd
from django.conf import settings
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase, override_settings
from sqlalchemy import create_engine, text
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.miscellaneous.write_sql import (
    normalize_if_exists,
    resolve_table,
    write_sql,
)

_LOADER = "node_editor.utils.miscellaneous.python_code.node._load_input_dataframe"


def _db_settings():
    return settings.DATABASES["default"]


class WriteSqlFormValidationTestCase(SimpleTestCase):
    """Pure form-data normalization — no database, no node."""

    def test_if_exists_defaults_to_the_non_destructive_mode(self):
        self.assertEqual(normalize_if_exists(None), "append")
        self.assertEqual(normalize_if_exists(""), "append")

    def test_if_exists_accepts_the_three_modes_case_insensitively(self):
        self.assertEqual(normalize_if_exists("REPLACE"), "replace")
        self.assertEqual(normalize_if_exists(" Fail "), "fail")

    def test_unknown_if_exists_mode_raises(self):
        with self.assertRaises(ValueError):
            normalize_if_exists("truncate")

    def test_table_is_required(self):
        with self.assertRaises(ValueError):
            resolve_table({})
        with self.assertRaises(ValueError):
            resolve_table({"table": "   "})

    def test_target_table_is_accepted_as_an_alias(self):
        self.assertEqual(resolve_table({"target_table": "orders"}), "orders")

    def test_a_sql_statement_in_the_table_field_is_rejected(self):
        """The Table field takes a name; a pasted statement should say so plainly."""
        with self.assertRaises(ValueError):
            resolve_table({"table": "orders; DROP TABLE customers"})

    def test_node_item_id_is_required(self):
        with self.assertRaises(ValueError):
            write_sql({"execute_write": True, "table": "orders"})

    def test_without_execute_write_nothing_runs(self):
        """
        Every panel save runs this handler. Without the explicit flag it must
        neither look at the upstream data nor touch the database — it just
        keeps whatever output the node already had.
        """
        result = write_sql({
            "node_item_id": 1,
            "table": "orders",
            "host": "localhost",
            "database": "nope",
            "username": "nobody",
        })
        self.assertEqual(result, {"preserve_previous_output": True})


@override_settings(MEDIA_ROOT=tempfile.mkdtemp(prefix="node-tests-"))
class WriteSqlTestCase(TestCase):
    """
    MEDIA_ROOT is redirected to a temp directory: the test database is thrown
    away at the end of the run, but the parquet Wagtail Documents this node
    publishes are written through to the real filesystem, so without this every
    run would leave files behind in the developer's media folder.
    """

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(settings.MEDIA_ROOT, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        self.user = User.objects.create_user(username="writesqluser", password="pass")
        icon_file = get_test_image_file(filename="icon.jpg")
        self.icon_image = Image.objects.create(title="Icon", file=icon_file)
        self.category = NodeCategory.objects.create(
            name="Miscellaneous", icon="fa-database", header_class="bg-misc"
        )
        self.node_type = Node.objects.create(
            name="Write SQL", category=self.category, html_id="write_sql",
            type="misc", icon=self.icon_image, order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Write SQL",
            original_id="write_sql",
            name="Write SQL",
            html_id="writer1",
            type="misc",
            icon=self.icon_image,
        )

        self.table_name = f"write_sql_test_{uuid.uuid4().hex[:8]}"
        db = _db_settings()
        self.engine = create_engine(
            f"postgresql+psycopg2://{db['USER']}:{db['PASSWORD']}"
            f"@{db['HOST'] or 'localhost'}:{db['PORT'] or 5432}/{db['NAME']}"
        )
        self.upstream = pd.DataFrame(
            [
                {"region": "North", "signups": 10},
                {"region": "South", "signups": 20},
            ]
        )

    def tearDown(self):
        with self.engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {self.table_name}"))
        self.engine.dispose()

    def _form_data(self, **overrides):
        db = _db_settings()
        form_data = {
            "node_item_id": self.node_item.id,
            "execute_write": True,
            "db_type": "postgresql",
            "host": db["HOST"] or "localhost",
            "port": int(db["PORT"]) if db["PORT"] else 5432,
            "database": db["NAME"],
            "username": db["USER"],
            "password": db["PASSWORD"],
            "table": self.table_name,
        }
        form_data.update(overrides)
        return form_data

    def _write(self, df=None, **overrides):
        with patch(_LOADER, return_value=(self.upstream if df is None else df, None)):
            return write_sql(self._form_data(**overrides))

    def _table_rows(self):
        with self.engine.begin() as conn:
            return conn.execute(text(f"SELECT COUNT(*) FROM {self.table_name}")).scalar()

    def test_write_creates_the_table_and_persists_parquet(self):
        result = self._write()

        self.assertEqual(self._table_rows(), 2)
        self.assertEqual(result["rows_written"], 2)
        self.assertEqual(result["stats"]["rows"], 2)
        self.assertEqual(result["stats"]["columns"], 2)
        self.assertIn("region", result["stats"]["column_names"])
        self.assertIsNotNone(result["parquet_file_id"])
        self.assertEqual(result["table"], self.table_name)
        self.assertEqual(result["if_exists"], "append")

    def test_append_returns_the_whole_table_not_just_the_new_rows(self):
        """The point of the node's output contract: downstream sees the table."""
        self._write()
        result = self._write()

        self.assertEqual(self._table_rows(), 4)
        self.assertEqual(result["rows_written"], 2)
        self.assertEqual(result["rows_in_table"], 4)
        self.assertEqual(result["stats"]["rows"], 4)
        self.assertTrue(result["returned_full_table"])

    def test_return_full_table_off_passes_the_written_rows_through(self):
        self._write()
        result = self._write(return_full_table=False)

        # The table really does hold 4 rows now; the node just doesn't re-read it.
        self.assertEqual(self._table_rows(), 4)
        self.assertEqual(result["rows_written"], 2)
        self.assertEqual(result["stats"]["rows"], 2)
        self.assertFalse(result["returned_full_table"])

    def test_replace_drops_the_existing_rows(self):
        self._write()
        result = self._write(if_exists="replace")

        self.assertEqual(self._table_rows(), 2)
        self.assertEqual(result["stats"]["rows"], 2)
        self.assertEqual(result["if_exists"], "replace")

    def test_fail_mode_on_an_existing_table_reports_inline(self):
        self._write()
        result = self._write(if_exists="fail")

        self.assertEqual(result.get("pipeline_status"), "error")
        self.assertEqual(self._table_rows(), 2)

    def test_chunksize_splits_the_write_without_changing_the_result(self):
        result = self._write(chunksize=1)

        self.assertEqual(self._table_rows(), 2)
        self.assertEqual(result["rows_written"], 2)

    def test_bad_chunksize_raises(self):
        with self.assertRaises(ValueError):
            self._write(chunksize=0)

    def test_missing_table_raises(self):
        with self.assertRaises(ValueError):
            self._write(table="")

    def test_unreachable_database_returns_pipeline_error(self):
        result = self._write(database="database_that_does_not_exist")

        self.assertEqual(result.get("pipeline_status"), "error")
        self.assertIn("SQL write failed", result.get("error", ""))

    def test_missing_upstream_data_raises(self):
        error = {"error": "No input data. Run the parent node first."}
        with patch(_LOADER, return_value=(None, error)):
            with self.assertRaises(ValueError):
                write_sql(self._form_data())
