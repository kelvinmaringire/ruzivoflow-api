"""
Coverage for the read_sql node: builds a SQLAlchemy engine from formData
connection properties, runs pandas.read_sql, and persists the result as a
Parquet document the same way read_csv/get_api do.

Uses the app's own configured Postgres connection (docker-compose's `db`
service) as the target database — a throwaway table is created directly
through SQLAlchemy (its own connection, committed independently of Django's
per-test transaction) so read_sql's own engine can see it.
"""
import uuid

from django.conf import settings
from django.contrib.auth.models import User
from django.test import TestCase
from sqlalchemy import create_engine, text
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.data.read_sql import read_sql


def _db_settings():
    return settings.DATABASES["default"]


class ReadSqlTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="sqluser", password="pass")
        icon_file = get_test_image_file(filename="icon.jpg")
        self.icon_image = Image.objects.create(title="Icon", file=icon_file)
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-database", header_class="bg-data"
        )
        self.node_type = Node.objects.create(
            name="Read SQL", category=self.category, html_id="read_sql",
            type="data", icon=self.icon_image, order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Read SQL",
            original_id="read_sql",
            name="Read SQL",
            html_id="reader1",
            type="data",
            icon=self.icon_image,
        )

        self.table_name = f"read_sql_test_{uuid.uuid4().hex[:8]}"
        db = _db_settings()
        self.engine = create_engine(
            f"postgresql+psycopg2://{db['USER']}:{db['PASSWORD']}"
            f"@{db['HOST'] or 'localhost'}:{db['PORT'] or 5432}/{db['NAME']}"
        )
        with self.engine.begin() as conn:
            conn.execute(text(f"CREATE TABLE {self.table_name} (region TEXT, signups INTEGER)"))
            conn.execute(
                text(f"INSERT INTO {self.table_name} (region, signups) VALUES ('North', 10), ('South', 20)")
            )

    def tearDown(self):
        with self.engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {self.table_name}"))
        self.engine.dispose()

    def _form_data(self, **overrides):
        db = _db_settings()
        form_data = {
            "node_item_id": self.node_item.id,
            "db_type": "postgresql",
            "host": db["HOST"] or "localhost",
            "port": int(db["PORT"]) if db["PORT"] else 5432,
            "database": db["NAME"],
            "username": db["USER"],
            "password": db["PASSWORD"],
            "query": f"SELECT * FROM {self.table_name} ORDER BY region",
        }
        form_data.update(overrides)
        return form_data

    def test_read_sql_returns_stats_and_persists_parquet(self):
        result = read_sql(self._form_data())

        self.assertEqual(result["stats"]["rows"], 2)
        self.assertEqual(result["stats"]["columns"], 2)
        self.assertIn("region", result["stats"]["column_names"])
        self.assertIsNotNone(result["parquet_file_id"])

    def test_read_sql_missing_query_raises(self):
        with self.assertRaises(ValueError):
            read_sql(self._form_data(query=""))

    def test_read_sql_missing_node_item_id_raises(self):
        with self.assertRaises(ValueError):
            read_sql(self._form_data(node_item_id=None))

    def test_read_sql_bad_query_returns_pipeline_error(self):
        result = read_sql(self._form_data(query="SELECT * FROM does_not_exist_table"))
        self.assertEqual(result.get("pipeline_status"), "error")
