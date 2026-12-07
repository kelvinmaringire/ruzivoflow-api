"""
`init_*_from_parent` runs when a chart node is wired to an upstream node, before
the user has picked any columns.

Its whole job is to mirror the parent's column list (so the panel's column
pickers have something to offer) and the parent's `parquet_file_id` (so a later
Generate can find the data through `_load_input_dataframe`). All eight chart
nodes implement it identically, so the behaviour is pinned once for all of them.
"""
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import (
    INIT_FUNCTIONS,
    FakeNodeItem,
    parent_response,
)


class NoParentTests(SimpleTestCase):
    def test_an_unconnected_node_asks_for_a_connection(self):
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                out = init(FakeNodeItem(has_parent=False))

                self.assertEqual(out["message"], "No parent connected.")
                self.assertIsNone(out["plotly_figure"])
                self.assertEqual(out["stats"], {"rows": 0, "columns": 0, "column_names": []})

    def test_no_parquet_id_is_offered_when_there_is_no_parent(self):
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                self.assertNotIn("parquet_file_id", init(FakeNodeItem(has_parent=False)))


class ParentNotRunYetTests(SimpleTestCase):
    def test_a_parent_that_has_never_run_asks_for_a_run(self):
        """No columns and no parquet file means the parent produced nothing yet."""
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                out = init(FakeNodeItem(parent_response(column_names=[])))

                self.assertEqual(out["message"], "Run the parent node first.")
                self.assertIsNone(out["plotly_figure"])

    def test_an_empty_parent_response_is_treated_the_same(self):
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                self.assertEqual(
                    init(FakeNodeItem({}))["message"], "Run the parent node first.",
                )

    def test_a_parent_response_of_none_is_treated_the_same(self):
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                self.assertEqual(
                    init(FakeNodeItem(None))["message"], "Run the parent node first.",
                )


class MirroredStatsTests(SimpleTestCase):
    def setUp(self):
        self.response = parent_response(
            column_names=["region", "revenue"], rows=5, columns=2, parquet_file_id=77,
        )

    def test_the_parent_columns_reach_the_panel(self):
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                out = init(FakeNodeItem(self.response))

                self.assertEqual(out["stats"]["column_names"], ["region", "revenue"])
                self.assertEqual(out["stats"]["rows"], 5)
                self.assertEqual(out["stats"]["columns"], 2)

    def test_the_parquet_id_is_carried_over_for_the_later_load(self):
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                self.assertEqual(init(FakeNodeItem(self.response))["parquet_file_id"], 77)

    def test_no_chart_is_drawn_and_no_message_is_shown_yet(self):
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                out = init(FakeNodeItem(self.response))

                self.assertIsNone(out["plotly_figure"])
                self.assertIsNone(out["message"])

    def test_a_missing_column_count_is_derived_from_the_names(self):
        response = parent_response(column_names=["a", "b", "c"])

        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                self.assertEqual(init(FakeNodeItem(response))["stats"]["columns"], 3)

    def test_a_missing_row_count_reads_as_zero(self):
        response = parent_response(column_names=["a"])

        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                self.assertEqual(init(FakeNodeItem(response))["stats"]["rows"], 0)

    def test_the_column_list_is_copied_not_shared_with_the_parent(self):
        """The panel's list must not be able to mutate the parent's saved stats."""
        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                response = parent_response(column_names=["region"])

                init(FakeNodeItem(response))["stats"]["column_names"].append("mutated")

                self.assertEqual(response["stats"]["column_names"], ["region"])

    def test_a_parquet_file_alone_is_enough_to_proceed(self):
        """A parent can hand over data without having published column names."""
        response = parent_response(column_names=[], parquet_file_id=12)

        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                out = init(FakeNodeItem(response))

                self.assertIsNone(out["message"])
                self.assertEqual(out["parquet_file_id"], 12)
                self.assertEqual(out["stats"]["column_names"], [])

    def test_no_parquet_key_is_added_when_the_parent_has_none(self):
        """The panel treats a missing key as 'nothing to load', not as id None."""
        response = parent_response(column_names=["region"])

        for name, init in INIT_FUNCTIONS:
            with self.subTest(node=name):
                self.assertNotIn("parquet_file_id", init(FakeNodeItem(response)))
