from django.test import SimpleTestCase

import pandas as pd

from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    preview_dataframe_slice,
)


class PreviewSliceTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({"n": list(range(1, 21))})  # 20 rows: 1..20

    def test_max_rows_5_is_head_only(self):
        out = preview_dataframe_slice(self.df, 5)
        self.assertEqual(list(out["n"]), [1, 2, 3, 4, 5])

    def test_max_rows_10_is_head_and_tail(self):
        out = preview_dataframe_slice(self.df, 10)
        self.assertEqual(list(out["n"]), [1, 2, 3, 4, 5, 16, 17, 18, 19, 20])
        self.assertEqual(len(out), 10)

    def test_short_frame_returned_whole_no_overlap(self):
        short = pd.DataFrame({"n": list(range(1, 8))})  # 7 rows
        out = preview_dataframe_slice(short, 10)
        self.assertEqual(list(out["n"]), list(range(1, 8)))
        self.assertEqual(len(out), 7)

    def test_exact_max_rows_returned_whole(self):
        exact = pd.DataFrame({"n": list(range(1, 11))})
        out = preview_dataframe_slice(exact, 10)
        self.assertEqual(list(out["n"]), list(range(1, 11)))

    def test_empty_dataframe(self):
        out = preview_dataframe_slice(pd.DataFrame(), 10)
        self.assertTrue(out.empty)

    def test_plotly_table_uses_head_tail_slice(self):
        fig = dataframe_to_plotly_table(self.df, max_rows=10)
        values = fig["data"][0]["cells"]["values"][0]
        self.assertEqual(values, ["1", "2", "3", "4", "5", "16", "17", "18", "19", "20"])
