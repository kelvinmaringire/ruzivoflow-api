"""
Coverage for the report's prose.

The important property is the one that keeps the node dependable: the report
must never fail because a language model was unavailable. Every failure mode
of the Gemini call — no key, network error, malformed JSON, empty prose — has
to land on the deterministic writer with the document still produced, and the
reason carried back so the panel can explain the plainer wording.

The second property is that the model is never the source of a number. The
facts handed to it are exactly the figures printed elsewhere in the same
document, so a reader can check any claim in the summary against the tables on
the following pages.
"""
from datetime import datetime, timezone
from unittest.mock import patch

from django.test import SimpleTestCase

from node_editor.utils.reporting import narrative as narrative_module
from node_editor.utils.reporting.collect import (
    ReportChart,
    ReportMetrics,
    ReportModel,
    ReportSource,
    ReportStep,
    ReportTable,
)

BAR_FIGURE = {
    "data": [
        {
            "type": "bar",
            "x": ["North", "South", "East", "West"],
            "y": [1200.0, 980.0, 1540.0, 760.0],
        }
    ],
    "layout": {"xaxis": {"title": {"text": "region"}}, "yaxis": {"title": {"text": "revenue"}}},
}


def sample_model() -> ReportModel:
    model = ReportModel(
        title="Q1 Revenue Report",
        subtitle="Regional performance",
        author="Analytics",
        workflow_name="Sales pipeline",
        generated_at=datetime(2026, 8, 13, 9, 30, tzinfo=timezone.utc),
    )
    model.sources = [ReportSource("Orders", "read_csv", "Read Csv", "Read a CSV file", 13, 9)]
    model.steps = [
        ReportStep(1, "Orders", "read_csv", "Read a CSV file", 13, 9),
        ReportStep(2, "By Region", "aggregation", "Summarised sum of revenue by region", 4, 2),
    ]
    model.charts = [
        ReportChart("Revenue", "bar_chart", "Revenue by region", BAR_FIGURE, "Bar chart of revenue")
    ]
    model.tables = [
        ReportTable("By Region", "By Region", ["region", "revenue"], [["North", "1,200"]], 4, 2)
    ]
    model.metrics = [ReportMetrics("Evaluation", "Evaluation", [("Accuracy", "0.9120")])]
    model.node_count = 4
    return model


class BuildFactsTestCase(SimpleTestCase):
    def test_facts_carry_the_numbers_behind_each_chart(self):
        facts = narrative_module.build_facts(sample_model())
        chart = facts["charts"][0]
        self.assertEqual(chart["data"]["columns"], ["region", "revenue"])
        self.assertEqual(len(chart["data"]["rows"]), 4)

    def test_facts_include_sources_steps_tables_and_metrics(self):
        facts = narrative_module.build_facts(sample_model())
        self.assertEqual(len(facts["sources"]), 1)
        self.assertEqual(len(facts["pipeline_steps"]), 2)
        self.assertEqual(facts["tables"][0]["total_rows"], 4)
        self.assertEqual(facts["model_metrics"][0]["metrics"]["Accuracy"], "0.9120")

    def test_author_instructions_are_passed_through_when_given(self):
        facts = narrative_module.build_facts(sample_model(), instructions="focus on regions")
        self.assertEqual(facts["author_instructions"], "focus on regions")

        self.assertNotIn("author_instructions", narrative_module.build_facts(sample_model()))


class FallbackNarrativeTestCase(SimpleTestCase):
    def test_writes_all_three_sections_without_a_model(self):
        result = narrative_module.build_narrative(sample_model(), use_ai=False)
        self.assertEqual(result.generated_by, "rules")
        self.assertTrue(result.executive_summary)
        self.assertTrue(result.findings)
        self.assertTrue(result.conclusion)

    def test_leads_with_the_strongest_comparison_it_can_make(self):
        result = narrative_module.build_narrative(sample_model(), use_ai=False)
        headline = result.findings[0]
        self.assertIn("East", headline)   # the largest
        self.assertIn("West", headline)   # the smallest
        self.assertIn("revenue", headline)

    def test_numbers_match_the_formatting_used_in_the_tables(self):
        """A finding a reader cannot reconcile with the table is worse than none."""
        result = narrative_module.build_narrative(sample_model(), use_ai=False)
        self.assertIn("1,540", result.findings[0])

    def test_source_rows_are_totalled_across_every_source(self):
        """
        A summary saying "totalling 13 rows" beside a Data Sources table
        listing 13 and 8 is visibly wrong, and that undermines every other
        figure in the report.
        """
        model = sample_model()
        model.sources.append(
            ReportSource("Customers", "read_sql", "Read Sql", "Read a table", 8, 5)
        )
        result = narrative_module.build_narrative(model, use_ai=False)
        self.assertIn("21", result.executive_summary)

    def test_does_not_repeat_the_workflow_name_as_a_word(self):
        """"the Sales pipeline pipeline" — the template used to double it up."""
        result = narrative_module.build_narrative(sample_model(), use_ai=False)
        self.assertNotIn("pipeline pipeline", result.executive_summary)

    def test_warnings_are_called_out(self):
        model = sample_model()
        model.warnings = ["Filter: column not found"]
        result = narrative_module.build_narrative(model, use_ai=False)
        self.assertTrue(any("Warnings" in f or "problem" in f for f in result.findings))
        self.assertIn("Resolve", result.conclusion)

    def test_an_empty_model_still_produces_prose(self):
        empty = ReportModel(
            title="Empty", subtitle="", author="", workflow_name="Nothing",
            generated_at=datetime.now(timezone.utc),
        )
        result = narrative_module.build_narrative(empty, use_ai=False)
        self.assertTrue(result.executive_summary)
        self.assertTrue(result.findings)

    def test_the_reader_is_told_no_model_was_involved(self):
        result = narrative_module.build_narrative(sample_model(), use_ai=False)
        self.assertIn("without a language model", result.conclusion)


class GeminiNarrativeTestCase(SimpleTestCase):
    RESPONSE = {
        "executive_summary": "East leads revenue at 1,540, ahead of North at 1,200.",
        "findings": ["East contributes the largest share", "West trails at 760"],
        "conclusion": "Focus Q2 effort on West.",
    }
    USAGE = {
        "prompt_tokens": 900,
        "completion_tokens": 120,
        "total_tokens": 1020,
        "model_name": "gemini-2.5-flash",
    }

    def test_uses_the_model_output_when_the_call_succeeds(self):
        with patch.object(
            narrative_module, "_call_gemini", return_value=(self.RESPONSE, self.USAGE)
        ):
            result = narrative_module.build_narrative(sample_model())

        self.assertEqual(result.generated_by, "gemini")
        self.assertEqual(result.executive_summary, self.RESPONSE["executive_summary"])
        self.assertEqual(len(result.findings), 2)
        self.assertEqual(result.usage["total_tokens"], 1020)
        self.assertFalse(result.error)

    def test_markdown_is_stripped_from_the_prose(self):
        """The document has its own styling; literal asterisks are a defect."""
        noisy = {
            "executive_summary": "**East** leads with `1,540`.",
            "findings": ["- *West* trails"],
            "conclusion": "## Next steps",
        }
        with patch.object(narrative_module, "_call_gemini", return_value=(noisy, {})):
            result = narrative_module.build_narrative(sample_model())

        self.assertEqual(result.executive_summary, "East leads with 1,540.")
        self.assertEqual(result.findings, ["West trails"])
        self.assertEqual(result.conclusion, "Next steps")

    def test_findings_given_as_a_block_of_text_are_split_into_bullets(self):
        with patch.object(
            narrative_module,
            "_call_gemini",
            return_value=({"findings": "first point\nsecond point"}, {}),
        ):
            result = narrative_module.build_narrative(sample_model())
        self.assertEqual(result.findings, ["first point", "second point"])

    def test_any_model_failure_falls_back_and_still_returns_prose(self):
        for label, error in (
            ("missing key", RuntimeError("GEMINI_API_KEY is not configured on the server.")),
            ("network", ConnectionError("connection reset")),
            ("bad json", ValueError("Gemini did not return valid JSON.")),
        ):
            with self.subTest(failure=label):
                with patch.object(narrative_module, "_call_gemini", side_effect=error):
                    result = narrative_module.build_narrative(sample_model())

                self.assertEqual(result.generated_by, "rules")
                self.assertTrue(result.executive_summary)
                self.assertTrue(result.findings)
                # The panel needs the reason to explain the plainer wording.
                self.assertIn(str(error), result.error)

    def test_empty_prose_from_the_model_falls_back_too(self):
        with patch.object(
            narrative_module,
            "_call_gemini",
            return_value=({"executive_summary": "", "findings": []}, {}),
        ):
            result = narrative_module.build_narrative(sample_model())

        self.assertEqual(result.generated_by, "rules")
        self.assertTrue(result.executive_summary)
        self.assertIn("no usable prose", result.error)

    def test_a_partial_response_is_topped_up_from_the_fallback(self):
        with patch.object(
            narrative_module,
            "_call_gemini",
            return_value=({"executive_summary": "East leads."}, {}),
        ):
            result = narrative_module.build_narrative(sample_model())

        self.assertEqual(result.generated_by, "gemini")
        self.assertEqual(result.executive_summary, "East leads.")
        self.assertTrue(result.findings, "missing findings should come from the rules writer")
        self.assertTrue(result.conclusion)

    def test_the_model_is_never_called_when_ai_is_switched_off(self):
        with patch.object(narrative_module, "_call_gemini") as call:
            narrative_module.build_narrative(sample_model(), use_ai=False)
        call.assert_not_called()
