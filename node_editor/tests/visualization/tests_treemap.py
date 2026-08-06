"""
Coverage for the Treemap node.

A treemap is the only hierarchical chart here: rows reference each other through
the parents column. When an ids column is supplied Plotly requires parents to
reference *ids*, but the panel stores human-readable label references — so the
node maps labels to ids first, and that mapping is where the interesting
failure modes live (unknown parents, ambiguous labels, duplicate ids).
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import patch_input, title_text, traces
from node_editor.utils.visualization import treemap as treemap_module
from node_editor.utils.visualization.treemap import (
    TREEMAP_ROOT_COLOR,
    _chart_title,
    _map_parent_labels_to_ids,
    _normalize_optional_str,
    _normalize_parent,
    _resolve_branchvalues,
    _resolve_colorscale,
    _resolve_ids_column,
    _resolve_labels_column,
    _resolve_maxdepth,
    _resolve_parents_column,
    _resolve_textinfo,
    _resolve_values_column,
    treemap,
)

TREE = pd.DataFrame({
    "name": ["root", "eu", "us", "france"],
    "parent": ["", "root", "root", "eu"],
    "revenue": [0.0, 10.0, 20.0, 5.0],
    "code": ["r", "e", "u", "f"],
})


def run_treemap(payload, *, df=TREE, err=None):
    with patch_input(treemap_module, df, err):
        return treemap(payload)


def form_data(**overrides):
    payload = {"node_item_id": 1, "labels_column": "name", "parents_column": "parent"}
    payload.update(overrides)
    return payload


class ResolveColumnTests(SimpleTestCase):
    def test_the_labels_aliases_are_read(self):
        for key in ("labels_column", "labelsColumn", "label_column", "labelColumn"):
            self.assertEqual(_resolve_labels_column({key: "name"}), "name", key)

    def test_the_parents_aliases_are_read(self):
        for key in ("parents_column", "parentsColumn", "parent_column", "parentColumn"):
            self.assertEqual(_resolve_parents_column({key: "parent"}), "parent", key)

    def test_the_values_aliases_are_read(self):
        for key in ("values_column", "valuesColumn", "value_column", "valueColumn"):
            self.assertEqual(_resolve_values_column({key: "revenue"}), "revenue", key)

    def test_the_ids_aliases_are_read(self):
        for key in ("ids_column", "idsColumn", "id_column", "idColumn"):
            self.assertEqual(_resolve_ids_column({key: "code"}), "code", key)

    def test_a_blank_choice_reads_as_none(self):
        self.assertIsNone(_resolve_labels_column({"labels_column": "  "}))
        self.assertIsNone(_resolve_values_column({}))


class ResolveColorscaleTests(SimpleTestCase):
    def test_a_chosen_scale_is_used(self):
        self.assertEqual(_resolve_colorscale({"colorscale": "Blues"}), "Blues")
        self.assertEqual(_resolve_colorscale({"colorScale": " Blues "}), "Blues")

    def test_no_scale_leaves_plotly_to_colour_the_tiles(self):
        """Unlike the heatmap, the treemap has no default scale to fall back on."""
        self.assertIsNone(_resolve_colorscale({}))
        self.assertIsNone(_resolve_colorscale({"colorscale": "  "}))
        self.assertIsNone(_resolve_colorscale({"colorscale": 7}))


class ResolveTextinfoTests(SimpleTestCase):
    def test_the_offered_choices_are_kept(self):
        for info in ("label", "value", "label+value", "percent parent", "none"):
            self.assertEqual(_resolve_textinfo({"textinfo": info}), info, info)

    def test_the_choice_is_case_insensitive(self):
        self.assertEqual(_resolve_textinfo({"textinfo": "LABEL+VALUE"}), "label+value")

    def test_an_unknown_choice_falls_back(self):
        self.assertEqual(_resolve_textinfo({"textinfo": "everything"}), "label+value")
        self.assertEqual(_resolve_textinfo({}), "label+value")


class ResolveBranchvaluesTests(SimpleTestCase):
    def test_the_two_offered_modes_are_kept(self):
        self.assertEqual(_resolve_branchvalues({"branchvalues": "total"}), "total")
        self.assertEqual(_resolve_branchvalues({"branchValues": "remainder"}), "remainder")

    def test_an_unknown_mode_falls_back_to_remainder(self):
        self.assertEqual(_resolve_branchvalues({"branchvalues": "sum"}), "remainder")
        self.assertEqual(_resolve_branchvalues({}), "remainder")


class ResolveMaxdepthTests(SimpleTestCase):
    def test_a_chosen_depth_is_used(self):
        self.assertEqual(_resolve_maxdepth({"maxdepth": 2}), 2)
        self.assertEqual(_resolve_maxdepth({"maxDepth": "3"}), 3)

    def test_no_limit_means_show_the_whole_tree(self):
        self.assertIsNone(_resolve_maxdepth({}))
        self.assertIsNone(_resolve_maxdepth({"maxdepth": ""}))
        self.assertIsNone(_resolve_maxdepth({"maxdepth": "deep"}))

    def test_a_depth_of_zero_or_less_is_ignored(self):
        self.assertIsNone(_resolve_maxdepth({"maxdepth": 0}))
        self.assertIsNone(_resolve_maxdepth({"maxdepth": -1}))


class NormalizeTests(SimpleTestCase):
    def test_a_label_is_trimmed(self):
        self.assertEqual(_normalize_optional_str("  eu  "), "eu")

    def test_a_blank_or_missing_label_reads_as_none(self):
        self.assertIsNone(_normalize_optional_str("   "))
        self.assertIsNone(_normalize_optional_str(None))
        self.assertIsNone(_normalize_optional_str(float("nan")))

    def test_a_missing_parent_is_the_empty_string_that_marks_a_root(self):
        """Plotly reads "" as 'no parent', which is what makes a row a root."""
        self.assertEqual(_normalize_parent(None), "")
        self.assertEqual(_normalize_parent(float("nan")), "")
        self.assertEqual(_normalize_parent("  "), "")

    def test_a_parent_reference_is_trimmed(self):
        self.assertEqual(_normalize_parent("  root "), "root")


class ParentLabelToIdTests(SimpleTestCase):
    def test_parent_labels_are_rewritten_as_ids(self):
        mapped, err = _map_parent_labels_to_ids(
            ["root", "eu"], ["", "root"], ["r", "e"],
        )

        self.assertIsNone(err)
        self.assertEqual(mapped, ["", "r"])

    def test_a_root_row_keeps_its_empty_parent(self):
        mapped, _ = _map_parent_labels_to_ids(["root"], [""], ["r"])

        self.assertEqual(mapped, [""])

    def test_a_parent_that_names_no_row_is_refused_by_name(self):
        mapped, err = _map_parent_labels_to_ids(["eu"], ["atlantis"], ["e"])

        self.assertIsNone(mapped)
        self.assertIn('"atlantis"', err)
        self.assertIn("not found in labels column", err)

    def test_several_unknown_parents_are_listed(self):
        _, err = _map_parent_labels_to_ids(
            ["a", "b"], ["nope1", "nope2"], ["1", "2"],
        )

        self.assertIn('"nope1"', err)
        self.assertIn('"nope2"', err)

    def test_a_label_used_by_two_different_ids_is_ambiguous(self):
        """With ids enabled the node cannot tell which row a parent means."""
        mapped, err = _map_parent_labels_to_ids(
            ["dup", "dup", "child"], ["", "", "dup"], ["id1", "id2", "id3"],
        )

        self.assertIsNone(mapped)
        self.assertIn("Ambiguous parent label", err)
        self.assertIn('"dup"', err)

    def test_a_repeated_label_that_maps_to_one_id_is_not_ambiguous(self):
        mapped, err = _map_parent_labels_to_ids(
            ["dup", "dup", "child"], ["", "", "dup"], ["id1", "id1", "id2"],
        )

        self.assertIsNone(err)
        self.assertEqual(mapped, ["", "", "id1"])


class ChartTitleTests(SimpleTestCase):
    def test_the_hierarchy_is_named(self):
        self.assertEqual(_chart_title("name", "parent", None), "name → parent")

    def test_the_values_column_is_added_when_there_is_one(self):
        self.assertEqual(_chart_title("name", "parent", "revenue"), "name → parent · revenue")


class ColumnValidationTests(SimpleTestCase):
    def test_labels_and_parents_are_both_required(self):
        self.assertEqual(
            run_treemap({"node_item_id": 1})["message"],
            "Choose distinct label and parent columns; optional columns must not duplicate them.",
        )

    def test_the_same_column_for_both_is_refused(self):
        self.assertEqual(
            run_treemap(form_data(parents_column="name"))["message"],
            "Choose distinct label and parent columns; optional columns must not duplicate them.",
        )

    def test_an_optional_column_may_not_repeat_a_required_one(self):
        self.assertEqual(
            run_treemap(form_data(values_column="name"))["message"],
            "Choose distinct label and parent columns; optional columns must not duplicate them.",
        )

    def test_a_missing_column_is_named(self):
        self.assertEqual(
            run_treemap(form_data(values_column="profit"))["message"],
            'Column not found in data: "profit"',
        )

    def test_a_labels_column_with_nothing_in_it_is_reported(self):
        df = pd.DataFrame({"name": [None, "  "], "parent": ["", ""]})

        self.assertEqual(
            run_treemap(form_data(), df=df)["message"],
            'Labels column "name" must contain non-empty values.',
        )

    def test_a_non_numeric_values_column_is_reported(self):
        df = pd.DataFrame({"name": ["a"], "parent": [""], "revenue": ["lots"]})

        self.assertEqual(
            run_treemap(form_data(values_column="revenue"), df=df)["message"],
            'Values column "revenue" must contain numeric data.',
        )

    def test_duplicate_ids_are_refused(self):
        df = pd.DataFrame({
            "name": ["a", "b"], "parent": ["", ""], "code": ["same", "same"],
        })

        self.assertEqual(
            run_treemap(form_data(ids_column="code"), df=df)["message"],
            'IDs column "code" must contain unique values.',
        )

    def test_an_unresolvable_parent_reference_is_reported(self):
        df = pd.DataFrame({
            "name": ["a", "b"], "parent": ["", "atlantis"], "code": ["1", "2"],
        })

        self.assertIn(
            "not found in labels column",
            run_treemap(form_data(ids_column="code"), df=df)["message"],
        )

    def test_a_missing_node_id_is_a_hard_error(self):
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_treemap({"labels_column": "name", "parents_column": "parent"})


class FigureTests(SimpleTestCase):
    def test_a_treemap_trace_is_produced(self):
        result = run_treemap(form_data())

        self.assertEqual(len(traces(result)), 1)
        self.assertEqual(traces(result)[0]["type"], "treemap")

    def test_the_hierarchy_reaches_the_trace(self):
        trace = traces(run_treemap(form_data()))[0]

        self.assertEqual(list(trace["labels"]), ["root", "eu", "us", "france"])
        self.assertEqual(list(trace["parents"]), ["", "root", "root", "eu"])

    def test_values_are_only_sent_when_a_column_was_chosen(self):
        with_values = traces(run_treemap(form_data(values_column="revenue")))[0]

        self.assertIn("values", with_values)
        self.assertNotIn("values", traces(run_treemap(form_data()))[0])

    def test_ids_turn_the_parent_references_into_id_references(self):
        trace = traces(run_treemap(form_data(ids_column="code")))[0]

        self.assertEqual(list(trace["ids"]), ["r", "e", "u", "f"])
        self.assertEqual(list(trace["parents"]), ["", "r", "r", "e"])

    def test_a_row_with_no_id_falls_back_to_its_label(self):
        df = pd.DataFrame({
            "name": ["root", "eu"], "parent": ["", "root"], "code": [None, "e"],
        })

        trace = traces(run_treemap(form_data(ids_column="code"), df=df))[0]

        self.assertEqual(list(trace["ids"]), ["root", "e"])

    def test_the_root_tile_is_transparent_so_labels_stay_readable(self):
        trace = traces(run_treemap(form_data()))[0]

        self.assertEqual(trace["root"]["color"], TREEMAP_ROOT_COLOR)

    def test_a_colorscale_only_applies_when_there_are_values_to_colour_by(self):
        with_values = traces(run_treemap(form_data(values_column="revenue", colorscale="Blues")))[0]
        without_values = traces(run_treemap(form_data(colorscale="Blues")))[0]

        self.assertEqual(with_values["marker"]["colorscale"][0][1], "rgb(247,251,255)")
        self.assertNotIn("colorscale", without_values.get("marker", {}))

    def test_the_display_options_reach_the_trace(self):
        trace = traces(run_treemap(form_data(
            textinfo="label", branchvalues="total", maxdepth=2, pathbar=False,
        )))[0]

        self.assertEqual(trace["textinfo"], "label")
        self.assertEqual(trace["branchvalues"], "total")
        self.assertEqual(trace["maxdepth"], 2)
        self.assertFalse(trace["pathbar"]["visible"])

    def test_the_title_names_the_hierarchy(self):
        self.assertEqual(title_text(run_treemap(form_data())), "name → parent")


class ResultTests(SimpleTestCase):
    def test_the_result_describes_what_was_plotted(self):
        result = run_treemap(form_data(theme="plotly", textinfo="label", branchvalues="total"))

        self.assertEqual(result["labels_column"], "name")
        self.assertEqual(result["parents_column"], "parent")
        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["textinfo"], "label")
        self.assertEqual(result["branchvalues"], "total")
        self.assertTrue(result["pathbar"])

    def test_the_optional_choices_are_only_reported_when_they_were_used(self):
        plain = run_treemap(form_data())

        self.assertNotIn("values_column", plain)
        self.assertNotIn("ids_column", plain)
        self.assertNotIn("colorscale", plain)
        self.assertNotIn("maxdepth", plain)

    def test_a_chosen_optional_column_is_echoed_back(self):
        result = run_treemap(form_data(
            values_column="revenue", ids_column="code", colorscale="Blues", maxdepth=3,
        ))

        self.assertEqual(result["values_column"], "revenue")
        self.assertEqual(result["ids_column"], "code")
        self.assertEqual(result["colorscale"], "Blues")
        self.assertEqual(result["maxdepth"], 3)

    def test_the_figure_is_mirrored_under_both_keys(self):
        result = run_treemap(form_data())

        self.assertEqual(result["figure"], result["plotly_figure"])

    def test_a_loader_error_reaches_the_panel(self):
        result = run_treemap(form_data(), df=None, err={"message": "No parent data."})

        self.assertEqual(result["message"], "No parent data.")

    def test_the_upstream_stats_are_kept_when_the_panel_sent_them(self):
        result = run_treemap(form_data(input_data={"stats": {"rows": 4}}))

        self.assertEqual(result["upstream_stats"], {"rows": 4})
