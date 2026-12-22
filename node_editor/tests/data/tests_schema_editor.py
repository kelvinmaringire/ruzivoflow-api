import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.parquet_io import dataframe_to_parquet_buffer
from node_editor.utils.data.schema_editor import (
    SchemaOpError,
    compile_schema_pipeline,
    execute_schema_editor,
)


class SchemaEditorAlignmentTests(SimpleTestCase):
    def test_compile_ui_pipeline_matches_frontend_shape(self):
        pipeline = [
            {
                "step": "rename",
                "enabled": True,
                "strict": False,
                "config": {"renames": [{"from": "A", "to": "a"}]},
            },
            {
                "step": "drop",
                "enabled": True,
                "strict": False,
                "config": {"columns": ["drop_me"]},
            },
            {
                "step": "duplicate",
                "enabled": True,
                "strict": False,
                "config": {"duplicates": [{"column": "a", "new_name": "a_copy"}]},
            },
            {
                "step": "dtypes",
                "enabled": True,
                "strict": False,
                "config": {
                    "overrides": [{"column": "a", "target_type": "int"}],
                },
            },
            {
                "step": "reorder",
                "enabled": True,
                "strict": False,
                "config": {"column_order": ["a", "a_copy"]},
            },
            {
                "step": "sort",
                "enabled": True,
                "strict": False,
                "stable_sort": True,
                "config": {
                    "sort_keys": [{"column": "a", "ascending": False}],
                    "limit_rows": 2,
                },
            },
            {
                "step": "rank",
                "enabled": True,
                "strict": False,
                "stable_sort": True,
                "config": {
                    "ranks": [
                        {
                            "column": "a",
                            "output_column": "rank_a",
                            "method": "dense",
                            "partition_by": [],
                        }
                    ],
                },
            },
        ]

        compiled = compile_schema_pipeline(pipeline)
        self.assertEqual(len(compiled), 7)
        self.assertEqual(compiled[0]["op"], "rename")
        self.assertEqual(compiled[3]["op"], "cast")
        self.assertEqual(compiled[3]["dtypes"][0]["dtype"], "int")
        self.assertEqual(compiled[5]["limit"], 2)

        df = pd.DataFrame({"A": ["1", "2", "3"], "drop_me": ["x", "y", "z"]})
        out = execute_schema_editor(
            df,
            {"schema_version": 1, "schema_pipeline": pipeline},
        )
        self.assertEqual(list(out.columns), ["a", "a_copy", "rank_a"])
        self.assertEqual(len(out), 2)

    def test_compiled_alias_fields(self):
        df = pd.DataFrame({"price": [1, 2], "qty": [3, 4]})
        compiled = [
            {
                "op": "sort",
                "strict": False,
                "sort_keys": [{"column": "price", "ascending": True}],
                "limit_rows": 1,
            }
        ]
        out = execute_schema_editor(df, {"schema_version": 1, "compiled": compiled})
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["price"], 1)

    def test_ui_dtype_targets(self):
        df = pd.DataFrame({"flag": ["true", "false"], "tag": ["A", "B"]})
        compiled = [
            {
                "op": "cast",
                "strict": False,
                "force_conversion": True,
                "invalid_conversion": "null",
                "dtypes": [
                    {"column": "flag", "dtype": "bool"},
                    {"column": "tag", "dtype": "category"},
                ],
            }
        ]
        out = execute_schema_editor(df, {"schema_version": 1, "compiled": compiled})
        self.assertTrue(pd.api.types.is_bool_dtype(out["flag"]))
        self.assertEqual(str(out["tag"].dtype), "category")

    def test_manual_dtype_cast_from_strings(self):
        df = pd.DataFrame(
            {
                "price": ["19.99", "29.50", "9.00"],
                "qty": ["1", "2", "3"],
                "name": ["foo", "bar", "baz"],
            }
        )
        pipeline = [
            {
                "step": "dtypes",
                "enabled": True,
                "strict": False,
                "config": {
                    "overrides": [
                        {"column": "price", "target_type": "float"},
                        {"column": "qty", "target_type": "int"},
                        {"column": "name", "target_type": "string"},
                    ],
                },
            }
        ]
        out = execute_schema_editor(df, {"schema_version": 1, "schema_pipeline": pipeline})
        self.assertEqual(out["price"].dtype, float)
        self.assertTrue(pd.api.types.is_integer_dtype(out["qty"]))
        self.assertTrue(pd.api.types.is_string_dtype(out["name"]))

    def test_calculate_numeric_and_text_columns(self):
        df = pd.DataFrame(
            {
                "unit_price": [4.5, 8.99],
                "quantity": [12, 5],
                "first_name": ["Alice", "Bob"],
                "surname": ["Smith", "Jones"],
            }
        )
        pipeline = [
            {
                "step": "calculate",
                "enabled": True,
                "strict": True,
                "config": {
                    "expressions": [
                        {
                            "output_column": "line_total",
                            "expression": "unit_price * quantity",
                        },
                        {
                            "output_column": "full_name",
                            "expression": "first_name + ' ' + surname",
                        },
                    ],
                },
            }
        ]
        out = execute_schema_editor(df, {"schema_version": 1, "schema_pipeline": pipeline})
        self.assertIn("line_total", out.columns)
        self.assertIn("full_name", out.columns)
        self.assertAlmostEqual(out.iloc[0]["line_total"], 54.0)
        self.assertEqual(out.iloc[0]["full_name"], "Alice Smith")

    def test_calculate_text_columns_object_dtype(self):
        """Parquet often yields object columns; string concat must still work."""
        df = pd.DataFrame(
            {
                "first_name": ["Alice", "Bob"],
                "surname": ["Smith", "Jones"],
            }
        )
        df["first_name"] = df["first_name"].astype(object)
        df["surname"] = df["surname"].astype(object)
        compiled = [
            {
                "op": "calculate",
                "strict": True,
                "expressions": [
                    {
                        "output_column": "full_name",
                        "expression": "first_name + ' ' + surname",
                    },
                ],
            }
        ]
        out = execute_schema_editor(df, {"schema_version": 1, "compiled": compiled})
        self.assertEqual(out.iloc[0]["full_name"], "Alice Smith")

    def test_calculate_strict_missing_column(self):
        df = pd.DataFrame({"a": [1]})
        compiled = [
            {
                "op": "calculate",
                "strict": True,
                "expressions": [
                    {"output_column": "b", "expression": "missing_col * 2"},
                ],
            }
        ]
        with self.assertRaises(SchemaOpError):
            execute_schema_editor(df, {"schema_version": 1, "compiled": compiled})

    def test_derive_op_no_longer_supported(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        with self.assertRaises(ValueError):
            execute_schema_editor(
                df,
                {
                    "schema_version": 1,
                    "compiled": [
                        {
                            "op": "derive",
                            "strict": False,
                            "columns": [{"name": "b", "expression": "a * 2"}],
                        }
                    ],
                },
            )


class SchemaEditorKeepModeTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})

    def _run(self, columns, *, strict=True, mode="keep"):
        step = {
            "step": "drop",
            "enabled": True,
            "strict": strict,
            "config": {"mode": mode, "columns": columns},
        }
        return execute_schema_editor(self.df, {"schema_version": 1, "schema_pipeline": [step]})

    def test_keep_retains_only_the_listed_columns_in_table_order(self):
        self.assertEqual(list(self._run(["c", "a"]).columns), ["a", "c"])

    def test_step_saved_without_a_mode_still_drops(self):
        self.assertEqual(list(self._run(["a"], mode=None).columns), ["b", "c"])

    def test_keep_uses_the_names_left_by_rename(self):
        compiled = [
            {"op": "drop", "mode": "keep", "columns": ["A"], "strict": True},
            {"op": "rename", "mapping": {"a": "A"}, "strict": True},
        ]
        out = execute_schema_editor(self.df, {"schema_version": 1, "compiled": compiled})
        self.assertEqual(list(out.columns), ["A"])

    def test_strict_keep_reports_a_missing_column(self):
        with self.assertRaises(SchemaOpError):
            self._run(["a", "gone"])

    def test_lenient_keep_skips_a_missing_column(self):
        self.assertEqual(list(self._run(["a", "gone"], strict=False).columns), ["a"])

    def test_keep_never_returns_an_empty_table(self):
        with self.assertRaises(SchemaOpError):
            self._run(["gone"], strict=False)

    def test_unknown_mode_is_rejected(self):
        compiled = [{"op": "drop", "mode": "keeep", "columns": ["a"]}]
        with self.assertRaises(SchemaOpError):
            execute_schema_editor(self.df, {"schema_version": 1, "compiled": compiled})


class SchemaEditorAddRowsTests(SimpleTestCase):
    def setUp(self):
        from datetime import date
        from decimal import Decimal

        self.df = pd.DataFrame({
            "name": ["a"],
            "qty": [1],
            "price": [1.5],
            "ok": [True],
            "day": [date(2026, 1, 1)],
            "at": pd.to_datetime(["2026-01-01 10:00"]),
            "tag": pd.Series(["x"], dtype="category"),
            "amount": [Decimal("1.10")],
        })

    def _add(self, *rows, **extra):
        compiled = [{"op": "add_rows", "rows": list(rows), "strict": True}]
        compiled += extra.get("then", [])
        return execute_schema_editor(self.df, {"schema_version": 1, "compiled": compiled})

    def test_values_take_the_column_types_and_survive_parquet(self):
        out = self._add({
            "name": "b", "qty": "2", "price": "2.5", "ok": "false", "day": "2026-02-03",
            "at": "2026-02-03T08:30", "tag": "new", "amount": "22.345",
        })
        self.assertEqual(len(out), 2)
        self.assertEqual(out["qty"].dtype, self.df["qty"].dtype)
        self.assertEqual(out["at"].dtype, self.df["at"].dtype)
        self.assertEqual(out["ok"].dtype, bool)
        self.assertEqual(str(out["tag"].dtype), "category")
        self.assertEqual(out["tag"].iloc[1], "new")
        buffer = dataframe_to_parquet_buffer(out)
        self.assertEqual(len(pd.read_parquet(buffer)), 2)

    def test_blanks_do_not_change_whole_numbers_or_booleans(self):
        out = self._add({"name": "b"})
        self.assertEqual(str(out["qty"].dtype), "Int64")
        self.assertEqual(str(out["ok"].dtype), "boolean")
        self.assertTrue(pd.isna(out["qty"].iloc[1]))
        self.assertEqual(len(pd.read_parquet(dataframe_to_parquet_buffer(out))), 2)

    def test_a_value_that_does_not_fit_names_the_row_and_column(self):
        for column, text in (
            ("qty", "abc"), ("qty", "1.5"), ("qty", "1e30"), ("price", "nan"),
            ("ok", "maybe"), ("day", "03/02/2026"), ("at", "today"),
        ):
            with self.subTest(column=column, text=text):
                with self.assertRaisesRegex(SchemaOpError, f'row 1, column "{column}"'):
                    self._add({column: text})

    def test_an_all_blank_row_is_ignored(self):
        self.assertEqual(len(self._add({"name": "  ", "qty": None})), 1)

    def test_typed_rows_go_through_the_later_steps(self):
        out = self._add({"qty": "5"}, then=[
            {"op": "sort", "by": ["qty"], "ascending": [False]},
            {"op": "calculate", "expressions": [{"output_column": "d", "expression": "qty * 2"}]},
        ])
        self.assertEqual(out["d"].tolist(), [10, 2])

    def test_strict_reports_a_column_the_input_lost(self):
        with self.assertRaises(SchemaOpError):
            self._add({"gone": "1"})

    def test_row_limit(self):
        with self.assertRaises(SchemaOpError):
            self._add(*[{"name": "b"}] * 201)
