import io
import json

import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.parquet_io import (
    dataframe_to_parquet_buffer,
    mixed_type_columns,
    sanitize_for_parquet,
)


class SanitizeForParquetTests(SimpleTestCase):
    def test_mixed_int_and_string_column_becomes_text(self):
        """The read_csv failure case: numeric rows plus suppressed-value markers."""
        df = pd.DataFrame({"Total Tested": [1, "s", 163, "s"]})
        self.assertEqual(mixed_type_columns(df), ["Total Tested"])

        out = sanitize_for_parquet(df)
        self.assertEqual(list(out["Total Tested"]), ["1", "s", "163", "s"])
        self.assertEqual(mixed_type_columns(out), [])

    def test_nulls_survive_stringification(self):
        df = pd.DataFrame({"col": [1, "s", None]})
        out = sanitize_for_parquet(df)
        self.assertEqual(list(out["col"][:2]), ["1", "s"])
        self.assertIsNone(out["col"][2])

    def test_list_and_dict_columns_become_json_text(self):
        df = pd.DataFrame({"payload": [{"a": 1}, [1, 2], "plain"]})
        out = sanitize_for_parquet(df)
        self.assertEqual(json.loads(out["payload"][0]), {"a": 1})
        self.assertEqual(json.loads(out["payload"][1]), [1, 2])
        self.assertEqual(out["payload"][2], "plain")

    def test_uniform_columns_are_left_alone(self):
        df = pd.DataFrame({"n": [1, 2, 3], "s": ["a", "b", "c"], "f": [1.5, 2.5, 3.5]})
        out = sanitize_for_parquet(df)
        pd.testing.assert_frame_equal(out, df)

    def test_int_float_mix_is_not_stringified(self):
        """pyarrow unifies these to double on its own - no need to lose the numbers."""
        df = pd.DataFrame({"n": [1, 2.5, 3]}, dtype=object)
        out = sanitize_for_parquet(df)
        self.assertEqual(list(out["n"]), [1, 2.5, 3])


class DataFrameToParquetBufferTests(SimpleTestCase):
    def test_mixed_column_round_trips_through_parquet(self):
        df = pd.DataFrame({"Total Tested": [1, "s", 163], "Mean Score": [62.9, "s", 90.2]})
        buffer = dataframe_to_parquet_buffer(df)

        restored = pd.read_parquet(io.BytesIO(buffer.read()))
        self.assertEqual(list(restored["Total Tested"]), ["1", "s", "163"])
        self.assertEqual(list(restored["Mean Score"]), ["62.9", "s", "90.2"])

    def test_buffer_is_rewound_for_the_caller(self):
        buffer = dataframe_to_parquet_buffer(pd.DataFrame({"a": [1]}))
        self.assertEqual(buffer.tell(), 0)
        self.assertTrue(buffer.read(4).startswith(b"PAR1"))


class ReadCsvDtypeInferenceTests(SimpleTestCase):
    """The regression itself: chunked inference is what produced int+str in one column."""

    CSV_HEADER = "School DBN,Total Tested,Mean Score\n"

    def _wide_csv(self):
        rows = ["01M184,32,90.2\n"] * 200_000
        rows.append("08X507,s,s\n")
        return io.StringIO(self.CSV_HEADER + "".join(rows))

    def test_whole_file_inference_yields_one_type(self):
        df = pd.read_csv(self._wide_csv(), low_memory=False)
        kinds = {type(v) for v in df["Total Tested"]}
        self.assertEqual(kinds, {str})

        # And the result is parquet-writable, which is what read_csv needs.
        dataframe_to_parquet_buffer(df)
