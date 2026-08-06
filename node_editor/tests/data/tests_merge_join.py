"""
Coverage for the Merge node's join itself — merge_pair and the parsing around it.

tests_merge_cardinality.py covers the guardrails (row/memory limits, rename
validation, multi-step keys). This covers what the node actually produces: the
four join types, the four ways a column collision can be resolved, and the
several shapes the editor's join-key payload can arrive in.

Overlapping *non-key* columns are the crux — two frames that both carry a
"name" column cannot both keep it, and which one survives is the user's choice.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.data.merge import (
    _align_key_counts,
    _apply_output_column_selection,
    _enforce_cardinality_policy,
    _join_cardinality_warnings,
    _join_relationship,
    _non_key_overlap,
    _normalize_manual_renames,
    _parse_join_key_mapping,
    _resolve_conflict_resolution,
    _side_key_stats,
    _validate_keys_in_frames,
    detect_join_cardinality,
    merge_pair,
)


LEFT = pd.DataFrame({
    "id": [1, 2, 3],
    "name": ["ann", "bob", "cid"],
    "region": ["US", "EU", "US"],
})

RIGHT = pd.DataFrame({
    "id": [1, 2, 4],
    "name": ["ANN", "BOB", "DEE"],
    "revenue": [10.0, 20.0, 40.0],
})


class ParseJoinKeyMappingTests(SimpleTestCase):
    def test_the_modern_join_keys_object(self):
        self.assertEqual(
            _parse_join_key_mapping({"join_keys": {"left": ["id"], "right": ["id"]}}),
            (["id"], ["id"]),
        )

    def test_the_camel_case_key(self):
        self.assertEqual(
            _parse_join_key_mapping({"joinKeys": {"left": ["a"], "right": ["b"]}}),
            (["a"], ["b"]),
        )

    def test_composite_keys_keep_their_pairing(self):
        left, right = _parse_join_key_mapping({
            "join_keys": {"left": ["region", "id"], "right": ["area", "ref"]},
        })

        self.assertEqual(left, ["region", "id"])
        self.assertEqual(right, ["area", "ref"])

    def test_key_names_are_trimmed(self):
        self.assertEqual(
            _parse_join_key_mapping({"join_keys": {"left": [" id "], "right": ["id"]}}),
            (["id"], ["id"]),
        )

    def test_the_key_mappings_list_form(self):
        self.assertEqual(
            _parse_join_key_mapping({"key_mappings": [{"left": "id", "right": "ref"}]}),
            (["id"], ["ref"]),
        )

    def test_the_key_mappings_entries_accept_several_field_names(self):
        self.assertEqual(
            _parse_join_key_mapping({"keyMappings": [{"leftOn": "id", "rightOn": "ref"}]}),
            (["id"], ["ref"]),
        )

    def test_the_plain_left_on_right_on_form(self):
        self.assertEqual(
            _parse_join_key_mapping({"left_on": ["id"], "right_on": ["ref"]}),
            (["id"], ["ref"]),
        )

    def test_uneven_left_on_right_on_lists_are_truncated_to_pairs(self):
        self.assertEqual(
            _parse_join_key_mapping({"left_on": ["a", "b"], "right_on": ["x"]}),
            (["a"], ["x"]),
        )

    def test_naming_no_keys_is_refused(self):
        with self.assertRaisesRegex(ValueError, "same non-zero length"):
            _parse_join_key_mapping({})

    def test_mismatched_join_key_lists_are_refused(self):
        with self.assertRaisesRegex(ValueError, "same non-zero length"):
            _parse_join_key_mapping({"join_keys": {"left": ["a", "b"], "right": ["x"]}})

    def test_empty_join_key_lists_are_refused(self):
        with self.assertRaisesRegex(ValueError, "same non-zero length"):
            _parse_join_key_mapping({"join_keys": {"left": [], "right": []}})


class JoinTypeTests(SimpleTestCase):
    def merge(self, how):
        return merge_pair(LEFT, RIGHT, {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "how": how,
            "conflict_resolution": "suffix",
        })

    def test_an_inner_join_keeps_only_matching_rows(self):
        out = self.merge("inner")

        self.assertEqual(sorted(out["id"]), [1, 2])

    def test_a_left_join_keeps_every_left_row(self):
        out = self.merge("left")

        self.assertEqual(sorted(out["id"]), [1, 2, 3])
        self.assertTrue(pd.isna(out.loc[out["id"] == 3, "revenue"].iloc[0]))

    def test_a_right_join_keeps_every_right_row(self):
        out = self.merge("right")

        self.assertEqual(sorted(out["id"]), [1, 2, 4])

    def test_an_outer_join_keeps_both_sides(self):
        out = self.merge("outer")

        self.assertEqual(sorted(out["id"]), [1, 2, 3, 4])

    def test_the_join_type_defaults_to_inner(self):
        out = merge_pair(LEFT, RIGHT, {"join_keys": {"left": ["id"], "right": ["id"]}})

        self.assertEqual(len(out), 2)

    def test_the_alternative_field_names_are_accepted(self):
        for key in ("join_type", "joinType"):
            out = merge_pair(LEFT, RIGHT, {
                "join_keys": {"left": ["id"], "right": ["id"]}, key: "left",
            })

            self.assertEqual(len(out), 3, key)

    def test_an_unknown_join_type_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "Unknown join type"):
            self.merge("sideways")

    def test_the_join_type_is_case_insensitive(self):
        out = merge_pair(LEFT, RIGHT, {
            "join_keys": {"left": ["id"], "right": ["id"]}, "how": "LEFT",
        })

        self.assertEqual(len(out), 3)


class JoinKeyTests(SimpleTestCase):
    def test_keys_with_different_names_on_each_side(self):
        right = RIGHT.rename(columns={"id": "ref"})

        out = merge_pair(LEFT, right, {
            "join_keys": {"left": ["id"], "right": ["ref"]}, "how": "inner",
        })

        self.assertEqual(len(out), 2)

    def test_a_composite_key_matches_on_every_part(self):
        left = pd.DataFrame({"region": ["US", "US"], "id": [1, 2], "v": [1, 2]})
        right = pd.DataFrame({"region": ["US", "EU"], "id": [1, 1], "w": [9, 8]})

        out = merge_pair(left, right, {
            "join_keys": {"left": ["region", "id"], "right": ["region", "id"]},
            "how": "inner",
        })

        self.assertEqual(len(out), 1)
        self.assertEqual(out["w"].iloc[0], 9)

    def test_a_key_missing_from_the_left_frame_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            merge_pair(LEFT, RIGHT, {
                "join_keys": {"left": ["nope"], "right": ["id"]}, "how": "inner",
            })

    def test_a_key_missing_from_the_right_frame_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            merge_pair(LEFT, RIGHT, {
                "join_keys": {"left": ["id"], "right": ["nope"]}, "how": "inner",
            })

    def test_explicit_keys_override_the_form_data(self):
        """Multi-step merges pass the step's own keys rather than the node's."""
        right = RIGHT.rename(columns={"id": "ref"})

        out = merge_pair(
            LEFT, right,
            {"join_keys": {"left": ["id"], "right": ["id"]}, "how": "inner"},
            left_on=["id"], right_on=["ref"],
        )

        self.assertEqual(len(out), 2)


class NonKeyOverlapTests(SimpleTestCase):
    def test_a_column_on_both_sides_is_an_overlap(self):
        overlap = _non_key_overlap(LEFT, RIGHT, ["id"], ["id"])

        self.assertEqual(overlap, ["name"])

    def test_the_join_keys_themselves_are_not_overlaps(self):
        """They are consumed by the join, not duplicated by it."""
        overlap = _non_key_overlap(LEFT, RIGHT, ["id"], ["id"])

        self.assertNotIn("id", overlap)

    def test_frames_that_share_only_their_key_have_no_overlap(self):
        right = RIGHT.drop(columns=["name"])

        self.assertEqual(_non_key_overlap(LEFT, right, ["id"], ["id"]), [])

    def test_a_column_named_as_a_key_on_the_other_side_is_not_an_overlap(self):
        left = pd.DataFrame({"a": [1], "b": [2]})
        right = pd.DataFrame({"b": [1], "c": [3]})

        self.assertEqual(_non_key_overlap(left, right, ["a"], ["b"]), [])


class ConflictResolutionTests(SimpleTestCase):
    def form(self, **overrides):
        payload = {"join_keys": {"left": ["id"], "right": ["id"]}, "how": "inner"}
        payload.update(overrides)
        return payload

    def test_suffixing_keeps_both_columns_apart(self):
        out = merge_pair(LEFT, RIGHT, self.form(conflict_resolution="suffix"))

        self.assertIn("name_left", out.columns)
        self.assertIn("name_right", out.columns)
        self.assertEqual(list(out["name_left"]), ["ann", "bob"])
        self.assertEqual(list(out["name_right"]), ["ANN", "BOB"])

    def test_the_suffixes_are_configurable(self):
        out = merge_pair(LEFT, RIGHT, self.form(
            conflict_resolution="suffix", left_suffix="_a", right_suffix="_b",
        ))

        self.assertIn("name_a", out.columns)
        self.assertIn("name_b", out.columns)

    def test_a_suffix_pair_can_be_given_as_a_list(self):
        out = merge_pair(LEFT, RIGHT, self.form(
            conflict_resolution="suffix", suffixes=["_x", "_y"],
        ))

        self.assertIn("name_x", out.columns)

    def test_identical_suffixes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "must be different"):
            merge_pair(LEFT, RIGHT, self.form(
                conflict_resolution="suffix", left_suffix="_s", right_suffix="_s",
            ))

    def test_dropping_the_right_column_keeps_the_left_one_unsuffixed(self):
        out = merge_pair(LEFT, RIGHT, self.form(conflict_resolution="drop_right"))

        self.assertIn("name", out.columns)
        self.assertNotIn("name_left", out.columns)
        self.assertEqual(list(out["name"]), ["ann", "bob"])

    def test_dropping_the_left_column_keeps_the_right_one(self):
        out = merge_pair(LEFT, RIGHT, self.form(conflict_resolution="drop_left"))

        self.assertEqual(list(out["name"]), ["ANN", "BOB"])

    def test_manual_renaming_keeps_both_under_the_chosen_name(self):
        out = merge_pair(LEFT, RIGHT, self.form(
            conflict_resolution="manual", manual_renames={"name": "name_upper"},
        ))

        self.assertEqual(list(out["name"]), ["ann", "bob"])
        self.assertEqual(list(out["name_upper"]), ["ANN", "BOB"])

    def test_manual_renaming_must_cover_every_overlap(self):
        right = RIGHT.assign(region=["a", "b", "c"])

        with self.assertRaisesRegex(ValueError, "Missing: region"):
            merge_pair(LEFT, right, self.form(
                conflict_resolution="manual", manual_renames={"name": "name_upper"},
            ))

    def test_manual_renaming_with_no_overlap_is_a_plain_join(self):
        right = RIGHT.drop(columns=["name"])

        out = merge_pair(LEFT, right, self.form(conflict_resolution="manual"))

        self.assertEqual(len(out), 2)

    def test_the_default_resolution_suffixes(self):
        out = merge_pair(LEFT, RIGHT, self.form())

        self.assertIn("name_left", out.columns)

    def test_an_unknown_resolution_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "Unknown conflict_resolution"):
            merge_pair(LEFT, RIGHT, self.form(conflict_resolution="improvise"))

    def test_the_inputs_are_left_untouched(self):
        before_left = LEFT.copy(deep=True)
        before_right = RIGHT.copy(deep=True)

        merge_pair(LEFT, RIGHT, self.form(conflict_resolution="drop_right"))

        pd.testing.assert_frame_equal(LEFT, before_left)
        pd.testing.assert_frame_equal(RIGHT, before_right)


class ResolveConflictResolutionTests(SimpleTestCase):
    def test_a_plain_string_names_the_mode(self):
        mode, renames = _resolve_conflict_resolution({"conflict_resolution": "drop_right"})

        self.assertEqual(mode, "drop_right")
        self.assertEqual(renames, {})

    def test_the_camel_case_field_is_accepted(self):
        mode, _ = _resolve_conflict_resolution({"conflictResolution": "drop_left"})

        self.assertEqual(mode, "drop_left")

    def test_it_defaults_to_suffixing(self):
        mode, _ = _resolve_conflict_resolution({})

        self.assertEqual(mode, "suffix")

    def test_a_nested_object_carries_its_own_renames(self):
        mode, renames = _resolve_conflict_resolution({
            "conflict_resolution": {"mode": "manual", "renames": {"name": "other"}},
        })

        self.assertEqual(mode, "manual")
        self.assertEqual(renames, {"name": "other"})

    def test_a_nested_object_defaults_to_manual(self):
        mode, _ = _resolve_conflict_resolution({"conflict_resolution": {"renames": {}}})

        self.assertEqual(mode, "manual")

    def test_top_level_renames_win_over_nested_ones(self):
        _mode, renames = _resolve_conflict_resolution({
            "conflict_resolution": {"mode": "manual", "renames": {"name": "nested"}},
            "manual_renames": {"name": "top"},
        })

        self.assertEqual(renames, {"name": "top"})

    def test_the_mode_is_lower_cased(self):
        mode, _ = _resolve_conflict_resolution({"conflict_resolution": "DROP_RIGHT"})

        self.assertEqual(mode, "drop_right")


class NormalizeManualRenamesTests(SimpleTestCase):
    def test_a_plain_mapping_passes_through(self):
        self.assertEqual(_normalize_manual_renames({"a": "b"}), {"a": "b"})

    def test_blank_targets_are_dropped(self):
        self.assertEqual(_normalize_manual_renames({"a": "  ", "b": None}), {})

    def test_a_list_of_mapping_objects_is_accepted(self):
        self.assertEqual(
            _normalize_manual_renames([{"column": "a", "new_name": "b"}]), {"a": "b"},
        )

    def test_the_several_field_names_the_editor_has_used(self):
        self.assertEqual(_normalize_manual_renames([{"from": "a", "to": "b"}]), {"a": "b"})
        self.assertEqual(
            _normalize_manual_renames([{"rightColumn": "a", "newName": "b"}]), {"a": "b"},
        )

    def test_nothing_to_rename_is_an_empty_mapping(self):
        self.assertEqual(_normalize_manual_renames(None), {})
        self.assertEqual(_normalize_manual_renames([]), {})

    def test_a_value_that_is_neither_object_nor_list_is_refused(self):
        with self.assertRaisesRegex(ValueError, "object or array"):
            _normalize_manual_renames("name=other")


class OutputColumnSelectionTests(SimpleTestCase):
    def form(self, **overrides):
        payload = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "how": "inner",
            "conflict_resolution": "drop_right",
        }
        payload.update(overrides)
        return payload

    def test_every_column_is_kept_by_default(self):
        out = merge_pair(LEFT, RIGHT, self.form())

        self.assertIn("region", out.columns)
        self.assertIn("revenue", out.columns)

    def test_the_chosen_columns_are_kept_in_order(self):
        out = merge_pair(LEFT, RIGHT, self.form(
            keep_all_columns=False, output_columns=["revenue", "id"],
        ))

        self.assertEqual(list(out.columns), ["revenue", "id"])

    def test_the_camel_case_fields_are_accepted(self):
        out = merge_pair(LEFT, RIGHT, self.form(
            keepAllColumns=False, outputColumns=["id"],
        ))

        self.assertEqual(list(out.columns), ["id"])

    def test_a_selection_is_ignored_while_keep_all_is_on(self):
        out = merge_pair(LEFT, RIGHT, self.form(output_columns=["id"]))

        self.assertGreater(len(out.columns), 1)

    def test_selecting_a_column_that_is_not_there_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            _apply_output_column_selection(LEFT, ["nope"])

    def test_several_missing_columns_are_all_named(self):
        with self.assertRaisesRegex(ValueError, "nope1.*nope2"):
            _apply_output_column_selection(LEFT, ["nope1", "nope2"])

    def test_selecting_nothing_keeps_everything(self):
        out = _apply_output_column_selection(LEFT, [])

        self.assertEqual(list(out.columns), list(LEFT.columns))


class KeyStatsTests(SimpleTestCase):
    def test_unique_keys_are_counted(self):
        stats = _side_key_stats(LEFT, ["id"])

        self.assertEqual(stats["row_count"], 3)
        self.assertEqual(stats["unique_keys"], 3)
        self.assertFalse(stats["has_duplicate_keys"])
        self.assertEqual(stats["max_key_frequency"], 1)

    def test_duplicates_are_detected_and_measured(self):
        df = pd.DataFrame({"id": [1, 1, 2]})

        stats = _side_key_stats(df, ["id"])

        self.assertTrue(stats["has_duplicate_keys"])
        self.assertEqual(stats["unique_keys"], 2)
        self.assertEqual(stats["duplicate_key_rows"], 2)
        self.assertEqual(stats["extra_rows_from_duplicates"], 1)
        self.assertEqual(stats["max_key_frequency"], 2)

    def test_a_composite_key_is_judged_as_a_whole(self):
        df = pd.DataFrame({"a": [1, 1], "b": ["x", "y"]})

        self.assertFalse(_side_key_stats(df, ["a", "b"])["has_duplicate_keys"])
        self.assertTrue(_side_key_stats(df, ["a"])["has_duplicate_keys"])

    def test_nulls_are_treated_as_a_key_value(self):
        df = pd.DataFrame({"id": [None, None]})

        self.assertTrue(_side_key_stats(df, ["id"])["has_duplicate_keys"])

    def test_an_empty_frame_reports_zeroes(self):
        stats = _side_key_stats(pd.DataFrame({"id": []}), ["id"])

        self.assertEqual(stats["row_count"], 0)
        self.assertFalse(stats["has_duplicate_keys"])

    def test_the_relationship_names_which_side_duplicates(self):
        self.assertEqual(_join_relationship(False, False), "one_to_one")
        self.assertEqual(_join_relationship(False, True), "one_to_many")
        self.assertEqual(_join_relationship(True, False), "many_to_one")
        self.assertEqual(_join_relationship(True, True), "many_to_many")

    def test_key_counts_are_aligned_per_key(self):
        df = pd.DataFrame({"id": [1, 1, 2]})

        counts = _align_key_counts(df, ["id"], count_name="n")

        self.assertEqual(sorted(counts["n"]), [1, 2])


class CardinalityWarningTests(SimpleTestCase):
    def cardinality(self, left, right, how="inner"):
        return detect_join_cardinality(left, right, ["id"], ["id"], how)

    def test_a_clean_join_raises_no_warning(self):
        left = pd.DataFrame({"id": [1, 2]})
        right = pd.DataFrame({"id": [1, 2]})

        self.assertEqual(_join_cardinality_warnings(self.cardinality(left, right)), [])

    def test_a_many_to_many_join_is_flagged_as_high_severity(self):
        left = pd.DataFrame({"id": [1, 1]})
        right = pd.DataFrame({"id": [1, 1]})

        warnings = _join_cardinality_warnings(self.cardinality(left, right))

        self.assertEqual(warnings[0]["severity"], "high")
        self.assertIn("Many-to-many", warnings[0]["message"])

    def test_a_one_to_many_join_is_flagged_as_medium(self):
        left = pd.DataFrame({"id": [1, 2]})
        right = pd.DataFrame({"id": [1, 1]})

        warnings = _join_cardinality_warnings(self.cardinality(left, right))

        self.assertEqual(warnings[0]["severity"], "medium")
        self.assertIn("One-to-many", warnings[0]["message"])

    def test_a_many_to_one_join_is_flagged_as_medium(self):
        left = pd.DataFrame({"id": [1, 1]})
        right = pd.DataFrame({"id": [1, 2]})

        warnings = _join_cardinality_warnings(self.cardinality(left, right))

        self.assertIn("Many-to-one", warnings[0]["message"])

    def test_the_warning_names_the_join_keys(self):
        left = pd.DataFrame({"id": [1, 1]})
        right = pd.DataFrame({"id": [1, 1]})

        warnings = _join_cardinality_warnings(self.cardinality(left, right))

        self.assertEqual(warnings[0]["columns"], ["id"])

    def test_a_row_explosion_adds_a_second_warning(self):
        left = pd.DataFrame({"id": [1] * 10})
        right = pd.DataFrame({"id": [1] * 10})

        warnings = _join_cardinality_warnings(self.cardinality(left, right))

        self.assertEqual(len(warnings), 2)
        self.assertIn("explode", warnings[1]["message"])


class CardinalityPolicyTests(SimpleTestCase):
    def many_to_many(self):
        left = pd.DataFrame({"id": [1, 1]})
        right = pd.DataFrame({"id": [1, 1]})
        return detect_join_cardinality(left, right, ["id"], ["id"], "inner")

    def test_a_many_to_many_join_is_allowed_by_default(self):
        _enforce_cardinality_policy({}, self.many_to_many())

    def test_it_can_be_blocked(self):
        with self.assertRaisesRegex(ValueError, "Many-to-many join blocked"):
            _enforce_cardinality_policy({"allow_many_to_many": False}, self.many_to_many())

    def test_the_camel_case_flag_is_accepted(self):
        with self.assertRaisesRegex(ValueError, "blocked"):
            _enforce_cardinality_policy({"allowManyToMany": False}, self.many_to_many())

    def test_blocking_does_not_affect_a_clean_join(self):
        left = pd.DataFrame({"id": [1, 2]})
        right = pd.DataFrame({"id": [1, 2]})
        cardinality = detect_join_cardinality(left, right, ["id"], ["id"], "inner")

        _enforce_cardinality_policy({"allow_many_to_many": False}, cardinality)


class ValidateKeysInFramesTests(SimpleTestCase):
    def test_keys_present_on_both_sides_pass(self):
        _validate_keys_in_frames(LEFT, RIGHT, ["id"], ["id"])

    def test_a_missing_left_key_is_named(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            _validate_keys_in_frames(LEFT, RIGHT, ["nope"], ["id"])

    def test_a_missing_right_key_is_named(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            _validate_keys_in_frames(LEFT, RIGHT, ["id"], ["nope"])


class EmptyFrameTests(SimpleTestCase):
    def form(self, how="inner"):
        return {"join_keys": {"left": ["id"], "right": ["id"]}, "how": how}

    def test_an_inner_join_with_an_empty_side_produces_nothing(self):
        empty = pd.DataFrame({"id": [], "revenue": []})

        out = merge_pair(LEFT, empty, self.form())

        self.assertEqual(len(out), 0)

    def test_a_left_join_with_an_empty_right_keeps_the_left_rows(self):
        empty = pd.DataFrame({"id": [], "revenue": []})

        out = merge_pair(LEFT, empty, self.form("left"))

        self.assertEqual(len(out), 3)

    def test_the_output_still_has_the_expected_columns(self):
        empty = pd.DataFrame({"id": [], "revenue": []})

        out = merge_pair(LEFT, empty, self.form())

        self.assertIn("revenue", out.columns)
        self.assertIn("region", out.columns)
