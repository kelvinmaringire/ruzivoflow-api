import pandas as pd
from django.test import SimpleTestCase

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
