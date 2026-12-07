"""
Coverage for the Get API node: turning an HTTP response body into a table, and
the shared parquet-artifact writer every data node persists its output through.

The response body is whatever the remote endpoint felt like returning — a list
of objects, a single object, a bare scalar, or a JSON string — so the shape
handling is the interesting part, along with the artifact being replaced rather
than duplicated when the node re-runs.
"""
import io
import json
import tempfile
from unittest.mock import patch

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file
from wagtail.models import Collection

from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.data.get_api import (
    _build_get_request_kwargs,
    _parse_response_body,
    _persist_response_snapshot,
    persist_node_parquet,
    response_data_to_dataframe,
)


MEDIA_ROOT = tempfile.mkdtemp()


class ResponseDataToDataFrameTests(SimpleTestCase):
    def test_a_list_of_objects_becomes_rows(self):
        df = response_data_to_dataframe([
            {"id": 1, "name": "ann"},
            {"id": 2, "name": "bob"},
        ])

        self.assertEqual(len(df), 2)
        self.assertEqual(sorted(df.columns), ["id", "name"])

    def test_nested_objects_are_flattened_into_dotted_columns(self):
        df = response_data_to_dataframe([{"id": 1, "user": {"city": "Cape Town"}}])

        self.assertIn("user.city", df.columns)
        self.assertEqual(df["user.city"].iloc[0], "Cape Town")

    def test_a_single_object_becomes_one_row(self):
        df = response_data_to_dataframe({"id": 1, "name": "ann"})

        self.assertEqual(len(df), 1)
        self.assertEqual(df["name"].iloc[0], "ann")

    def test_a_json_string_body_is_parsed_first(self):
        """A response with no JSON content-type arrives as text."""
        df = response_data_to_dataframe('[{"id": 1}]')

        self.assertEqual(len(df), 1)
        self.assertEqual(df["id"].iloc[0], 1)

    def test_an_empty_body_yields_no_rows(self):
        df = response_data_to_dataframe("   ")

        self.assertEqual(len(df), 0)

    def test_an_empty_list_yields_no_rows(self):
        self.assertEqual(len(response_data_to_dataframe([])), 0)

    def test_a_bare_scalar_is_wrapped_in_a_value_column(self):
        df = response_data_to_dataframe(42)

        self.assertEqual(list(df.columns), ["value"])
        self.assertEqual(df["value"].iloc[0], 42)

    def test_rows_with_different_keys_are_unioned(self):
        df = response_data_to_dataframe([{"a": 1}, {"b": 2}])

        self.assertEqual(sorted(df.columns), ["a", "b"])
        self.assertTrue(pd.isna(df["a"].iloc[1]))


class ParseResponseBodyTests(SimpleTestCase):
    class FakeResponse:
        def __init__(self, payload=None, text="", raises=False):
            self._payload = payload
            self.text = text
            self._raises = raises

        def json(self):
            if self._raises:
                raise ValueError("no json")
            return self._payload

    def test_a_json_body_is_decoded(self):
        response = self.FakeResponse(payload={"ok": True})

        self.assertEqual(_parse_response_body(response), {"ok": True})

    def test_a_non_json_body_falls_back_to_text(self):
        response = self.FakeResponse(raises=True, text="<html>hi</html>")

        self.assertEqual(_parse_response_body(response), "<html>hi</html>")


class BuildGetRequestKwargsTests(SimpleTestCase):
    def test_the_url_and_method_are_set(self):
        kwargs = _build_get_request_kwargs({"url": "https://api.test/items"})

        self.assertEqual(kwargs["method"], "GET")
        self.assertEqual(kwargs["url"], "https://api.test/items")

    def test_header_pairs_become_a_mapping(self):
        kwargs = _build_get_request_kwargs({
            "url": "https://api.test/items",
            "headers": [{"key": "X-Token", "value": "abc"}],
        })

        self.assertEqual(kwargs["headers"].get("X-Token"), "abc")

    def test_query_pairs_become_params(self):
        kwargs = _build_get_request_kwargs({
            "url": "https://api.test/items",
            "queryParams": [{"key": "page", "value": "2"}],
        })

        self.assertEqual(kwargs["params"], {"page": "2"})

    def test_the_snake_case_query_key_is_accepted(self):
        kwargs = _build_get_request_kwargs({
            "url": "https://api.test/items",
            "query_params": [{"key": "page", "value": "2"}],
        })

        self.assertEqual(kwargs["params"], {"page": "2"})

    def test_no_query_pairs_sends_no_params(self):
        kwargs = _build_get_request_kwargs({"url": "https://api.test/items"})

        self.assertIsNone(kwargs["params"])

    def test_a_bearer_token_is_applied_to_the_headers(self):
        kwargs = _build_get_request_kwargs({
            "url": "https://api.test/items",
            "auth": {"type": "bearer", "bearerToken": "tok123"},
        })

        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer tok123")

    def test_an_api_key_can_go_in_the_query_string(self):
        kwargs = _build_get_request_kwargs({
            "url": "https://api.test/items",
            "auth": {
                "type": "apikey",
                "apiKey": {"key": "api_key", "value": "abc", "location": "query"},
            },
        })

        self.assertEqual(kwargs["params"], {"api_key": "abc"})
        self.assertNotIn("api_key", kwargs["headers"])

    def test_an_api_key_defaults_to_a_header(self):
        kwargs = _build_get_request_kwargs({
            "url": "https://api.test/items",
            "auth": {"type": "apikey", "apiKey": {"key": "X-Api-Key", "value": "abc"}},
        })

        self.assertEqual(kwargs["headers"]["X-Api-Key"], "abc")

    def test_no_auth_adds_no_authorization_header(self):
        kwargs = _build_get_request_kwargs({"url": "https://api.test/items"})

        self.assertNotIn("Authorization", kwargs["headers"])

    def test_the_request_is_bounded_by_a_timeout(self):
        """A node run must not hang on an unresponsive endpoint."""
        kwargs = _build_get_request_kwargs({"url": "https://api.test/items"})

        self.assertGreater(kwargs["timeout"], 0)

    def test_a_missing_url_is_refused(self):
        with self.assertRaises(ValueError):
            _build_get_request_kwargs({})

    def test_a_url_that_is_not_http_is_refused(self):
        with self.assertRaises(ValueError):
            _build_get_request_kwargs({"url": "file:///etc/passwd"})


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class PersistNodeParquetTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="fetcher", password="pass12345")
        self.icon = Image.objects.create(
            title="Icon", file=get_test_image_file(filename="icon.jpg"),
        )
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-cloud", header_class="bg-data",
        )
        self.node_type = Node.objects.create(
            name="Get API", category=self.category, html_id="get_api",
            type="data", icon=self.icon, order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Get API",
            original_id="get_api",
            name="Get API",
            html_id="api1",
            type="data",
            icon=self.icon,
        )
        self.df = pd.DataFrame({"id": [1, 2], "name": ["ann", "bob"]})

    def test_the_artifact_is_titled_after_the_node(self):
        document = persist_node_parquet(self.node_item, self.df)

        self.assertEqual(document.title, "api1")
        self.assertEqual(document.collection.name, "Parquet")

    def test_the_artifact_round_trips_the_data(self):
        document = persist_node_parquet(self.node_item, self.df)

        with document.file.open("rb") as handle:
            reloaded = pd.read_parquet(io.BytesIO(handle.read()))

        self.assertEqual(list(reloaded["name"]), ["ann", "bob"])

    def test_re_running_replaces_the_artifact_rather_than_adding_one(self):
        first = persist_node_parquet(self.node_item, self.df)
        second = persist_node_parquet(self.node_item, pd.DataFrame({"id": [9]}))

        self.assertEqual(first.id, second.id)
        self.assertEqual(Document.objects.filter(title="api1").count(), 1)

    def test_the_replaced_artifact_holds_the_new_data(self):
        persist_node_parquet(self.node_item, self.df)
        document = persist_node_parquet(self.node_item, pd.DataFrame({"id": [9]}))

        with document.file.open("rb") as handle:
            reloaded = pd.read_parquet(io.BytesIO(handle.read()))

        self.assertEqual(list(reloaded["id"]), [9])

    def test_the_parquet_collection_is_created_as_a_tree_node(self):
        self.assertFalse(Collection.objects.filter(name="Parquet").exists())

        persist_node_parquet(self.node_item, self.df)

        collection = Collection.objects.get(name="Parquet")
        self.assertGreater(collection.depth, 1)

    def test_a_column_of_mixed_json_shapes_is_still_written(self):
        """jsonb columns from read_sql arrive as dicts and lists in one column,
        which pyarrow cannot infer a type for — the sanitizer handles it."""
        df = pd.DataFrame({"payload": [{"a": 1}, [1, 2], "plain"]})

        document = persist_node_parquet(self.node_item, df)

        self.assertIsNotNone(document.id)

    def test_two_nodes_keep_separate_artifacts(self):
        other = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Get API",
            original_id="get_api",
            name="Get API 2",
            html_id="api2",
            type="data",
            icon=self.icon,
        )

        first = persist_node_parquet(self.node_item, self.df)
        second = persist_node_parquet(other, self.df)

        self.assertNotEqual(first.id, second.id)


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class PersistResponseSnapshotTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="fetcher", password="pass12345")
        self.icon = Image.objects.create(
            title="Icon", file=get_test_image_file(filename="icon.jpg"),
        )
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-cloud", header_class="bg-data",
        )
        self.node_type = Node.objects.create(
            name="Get API", category=self.category, html_id="get_api",
            type="data", icon=self.icon, order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Get API",
            original_id="get_api",
            name="Get API",
            html_id="api1",
            type="data",
            icon=self.icon,
            formData={"url": "https://api.test/items"},
        )

    def test_the_live_response_is_written_back_onto_the_node(self):
        """The panel reads formData.response, so a run has to leave it there."""
        _persist_response_snapshot(self.node_item, {"status": 200, "data": [{"id": 1}]})

        self.node_item.refresh_from_db()
        self.assertEqual(self.node_item.formData["response"]["status"], 200)

    def test_the_existing_configuration_is_kept(self):
        _persist_response_snapshot(self.node_item, {"status": 200})

        self.node_item.refresh_from_db()
        self.assertEqual(self.node_item.formData["url"], "https://api.test/items")

    def test_the_node_id_is_recorded_for_the_next_save(self):
        _persist_response_snapshot(self.node_item, {"status": 200})

        self.node_item.refresh_from_db()
        self.assertEqual(self.node_item.formData["node_item_id"], self.node_item.id)

    def test_a_later_run_replaces_the_previous_response(self):
        _persist_response_snapshot(self.node_item, {"status": 200})
        _persist_response_snapshot(self.node_item, {"status": 500})

        self.node_item.refresh_from_db()
        self.assertEqual(self.node_item.formData["response"]["status"], 500)
