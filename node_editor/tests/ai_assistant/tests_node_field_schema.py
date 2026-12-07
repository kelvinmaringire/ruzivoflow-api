from django.test import SimpleTestCase

from node_editor.ai_assistant.node_field_schema import (
    missing_required_fields,
)
from node_editor.utils.node_schemas import default_form_data


class MissingRequiredFieldsTestCase(SimpleTestCase):
    def test_reader_node_needs_file_id(self):
        self.assertEqual(missing_required_fields("read_csv", {}), ["file_id"])
        self.assertEqual(missing_required_fields("read_csv", {"file_id": 5}), [])

    def test_bar_chart_needs_both_columns(self):
        self.assertEqual(missing_required_fields("bar_chart", {"x_column": "a"}), ["y_column"])
        self.assertEqual(
            missing_required_fields("bar_chart", {"x_column": "a", "y_column": "b"}), []
        )

    def test_text_loader_needs_a_file(self):
        self.assertEqual(missing_required_fields("text_loader", {}), ["file_id", "split_mode"])

    def test_text_loader_split_mode_comes_from_its_schema_default(self):
        """It is listed as required only so the Planner sees its enum — the
        Builder fills it from default_form_data, so a node with a file is
        complete without the Planner having said anything about splitting."""
        form_data = {**default_form_data("text_loader"), "file_id": 5}

        self.assertEqual(form_data["split_mode"], "document")
        self.assertEqual(missing_required_fields("text_loader", form_data), [])

    def test_text_cleaner_with_every_operation_off_is_flagged(self):
        """The default formData has all twelve keys present and all false —
        truthy at the top level, and a complete no-op at run time."""
        form_data = default_form_data("text_cleaner")

        self.assertTrue(form_data["operations"])
        self.assertTrue(missing_required_fields("text_cleaner", form_data))

    def test_text_cleaner_with_one_operation_on_passes(self):
        form_data = {**default_form_data("text_cleaner")}
        form_data["operations"] = {**form_data["operations"], "lowercase": True}

        self.assertEqual(missing_required_fields("text_cleaner", form_data), [])

    def test_text_cleaner_accepts_a_bare_list_of_operations(self):
        self.assertEqual(
            missing_required_fields("text_cleaner", {"operations": ["lowercase"]}), [],
        )

    def test_text_cleaner_reports_a_misspelled_operation(self):
        """Better a fixable report than a run that dies on the node."""
        missing = missing_required_fields("text_cleaner", {"operations": {"remove_url": True}})

        self.assertTrue(missing)
        self.assertIn("remove_url", missing[0])

    def test_tokenizer_defaults_are_complete(self):
        """mode is listed as required only so the Planner sees its enum; the
        Builder fills it from default_form_data."""
        form_data = default_form_data("tokenizer")

        self.assertEqual(form_data["mode"], "word")
        self.assertEqual(missing_required_fields("tokenizer", form_data), [])

    def test_tokenizer_accepts_every_documented_mode(self):
        for mode in ("word", "sentence", "subword", "character"):
            self.assertEqual(missing_required_fields("tokenizer", {"mode": mode}), [])

    def test_tokenizer_reports_a_mode_it_does_not_have(self):
        """Better a fixable report than a run that dies on the node."""
        missing = missing_required_fields("tokenizer", {"mode": "syllable"})

        self.assertTrue(missing)
        self.assertIn("syllable", missing[0])

    def test_text_embedding_without_the_execute_flag_is_flagged(self):
        """Without it the node saves its settings and produces no vectors, and
        every node downstream then fails on missing input."""
        missing = missing_required_fields("text_embedding", {"provider": "tfidf"})

        self.assertTrue(missing)
        self.assertIn("execute_embedding", missing[0])

    def test_text_embedding_with_the_execute_flag_passes(self):
        self.assertEqual(
            missing_required_fields(
                "text_embedding", {"provider": "tfidf", "execute_embedding": True},
            ),
            [],
        )

    def test_text_embedding_reports_a_provider_it_does_not_have(self):
        missing = missing_required_fields(
            "text_embedding", {"provider": "nomic", "execute_embedding": True},
        )

        self.assertTrue(missing)
        self.assertIn("nomic", missing[0])

    def test_text_embedding_reports_a_pooling_it_does_not_have(self):
        missing = missing_required_fields(
            "text_embedding",
            {"provider": "spacy", "pooling": "VIBES", "execute_embedding": True},
        )

        self.assertTrue(missing)
        # Quoted as the node normalized it, not as it arrived — pooling is
        # matched case-insensitively, so "VIBES" is reported as "vibes".
        self.assertIn("vibes", missing[0])

    def test_text_embedding_reports_something_that_is_not_a_model_name(self):
        missing = missing_required_fields(
            "text_embedding",
            {
                "provider": "spacy", "spacy_model": "the big english one",
                "execute_embedding": True,
            },
        )

        self.assertTrue(missing)
        self.assertIn("the big english one", missing[0])

    def test_text_embedding_does_not_reject_a_model_that_is_merely_uninstalled(self):
        """Whether en_core_web_lg is on this server is an administrator's
        business. Failing the plan for it would make the assistant refuse to
        build a workflow that a five-second install would run."""
        self.assertEqual(
            missing_required_fields("text_embedding", {
                "provider": "spacy", "spacy_model": "en_core_web_lg",
                "execute_embedding": True,
            }),
            [],
        )

    def test_text_classification_with_labels_that_have_no_keywords_is_flagged(self):
        """The quiet failure: a labels list that looks complete and classifies
        the whole table as "unclassified"."""
        missing = missing_required_fields("text_classification", {
            "method": "keywords",
            "labels": [{"name": "Payment"}, {"name": "Refund"}],
        })

        self.assertTrue(missing)
        self.assertIn("keywords", missing[0])

    def test_text_classification_with_real_keywords_passes(self):
        self.assertEqual(
            missing_required_fields("text_classification", {
                "method": "keywords",
                "labels": [
                    {"name": "Payment", "keywords": ["card"]},
                    {"name": "Refund", "keywords": ["refund"]},
                ],
            }),
            [],
        )

    def test_text_classification_with_one_label_is_flagged(self):
        missing = missing_required_fields("text_classification", {
            "method": "keywords",
            "labels": [{"name": "Payment", "keywords": ["card"]}],
        })

        self.assertTrue(missing)
        self.assertIn("two labels", missing[0])

    def test_text_classification_binary_with_too_many_labels_is_flagged(self):
        missing = missing_required_fields("text_classification", {
            "method": "keywords",
            "classification_type": "binary",
            "labels": [
                {"name": "A", "keywords": ["a"]},
                {"name": "B", "keywords": ["b"]},
                {"name": "C", "keywords": ["c"]},
            ],
        })

        self.assertTrue(missing)
        self.assertIn("exactly two", missing[0])

    def test_sentiment_analysis_defaults_are_complete(self):
        """Every field has a default, so a freshly dropped node is runnable."""
        form_data = default_form_data("sentiment_analysis")

        self.assertEqual(form_data["scale"], "three")
        self.assertEqual(missing_required_fields("sentiment_analysis", form_data), [])

    def test_sentiment_analysis_accepts_both_scales(self):
        for scale in ("three", "five"):
            self.assertEqual(
                missing_required_fields("sentiment_analysis", {"scale": scale}), [],
            )

    def test_sentiment_analysis_reports_a_scale_it_does_not_have(self):
        missing = missing_required_fields("sentiment_analysis", {"scale": "seven"})

        self.assertTrue(missing)
        self.assertIn("seven", missing[0])

    def test_sentiment_analysis_reports_a_broken_lexicon(self):
        """A score that is not a number would fail at run time; better to say
        which word is wrong before the workflow is built."""
        missing = missing_required_fields("sentiment_analysis", {
            "scale": "three", "extra_lexicon": {"wicked": "very good"},
        })

        self.assertTrue(missing)
        self.assertIn("wicked", missing[0])

    def test_sentiment_analysis_does_not_reject_a_model_merely_uninstalled(self):
        """Whether a pipeline is on this server is an administrator's business,
        the same judgement Text Embedding makes."""
        self.assertEqual(
            missing_required_fields("sentiment_analysis", {
                "scale": "three", "spacy_model": "en_core_web_lg",
            }),
            [],
        )

    def test_save_document_with_a_format_passes(self):
        self.assertEqual(missing_required_fields("save_document", {"format": "pdf"}), [])

    def test_save_document_without_a_format_is_flagged(self):
        """Writing a .txt when the workflow wanted a .pdf produces a file
        nobody asked for and no error to notice it by."""
        missing = missing_required_fields("save_document", {"file_name": "handbook"})

        self.assertTrue(missing)
        self.assertIn("format", missing[0].lower())

    def test_save_document_reports_a_format_it_cannot_write(self):
        missing = missing_required_fields("save_document", {"format": "odt"})

        self.assertTrue(missing)
        self.assertIn("odt", missing[0])

    def test_ner_with_only_an_output_mode_passes(self):
        """Every other setting has a default worth having."""
        self.assertEqual(missing_required_fields("ner", {"output_mode": "entities"}), [])

    def test_ner_without_an_output_mode_is_flagged(self):
        """The three shapes feed different next nodes, so the Planner has to
        pick one rather than fall into the default."""
        missing = missing_required_fields("ner", {"entity_types": ["PERSON"]})

        self.assertTrue(missing)
        self.assertIn("output_mode", missing[0].lower())

    def test_ner_reports_an_output_shape_it_does_not_have(self):
        missing = missing_required_fields("ner", {"output_mode": "highlighted"})

        self.assertTrue(missing)
        self.assertIn("highlighted", missing[0])

    def test_ner_catches_spacys_own_label_being_used_as_a_type(self):
        """The likeliest mistake an AI-written config makes here: spaCy calls a
        city GPE and this node calls it LOCATION."""
        missing = missing_required_fields(
            "ner", {"output_mode": "entities", "entity_types": ["GPE"]},
        )

        self.assertTrue(missing)
        self.assertIn("LOCATION", missing[0])

    def test_ner_accepts_custom_phrases_with_types_of_their_own(self):
        self.assertEqual(
            missing_required_fields("ner", {
                "output_mode": "entities",
                "extra_entities": [{"text": "Econet Wireless", "type": "ORGANIZATION"}],
            }),
            [],
        )

    def test_ner_catches_a_custom_phrase_with_no_type(self):
        missing = missing_required_fields("ner", {
            "output_mode": "entities", "extra_entities": [{"text": "Buddie"}],
        })

        self.assertTrue(missing)
        self.assertIn("Buddie", missing[0])

    def test_similarity_search_without_a_query_is_flagged(self):
        """Every other setting refines an answer the node cannot produce
        without one."""
        missing = missing_required_fields("similarity_search", {"metric": "cosine"})

        self.assertTrue(missing)
        self.assertIn("query", missing[0].lower())

    def test_similarity_search_with_a_query_passes(self):
        self.assertEqual(
            missing_required_fields(
                "similarity_search", {"query": "how do I reset my password"},
            ),
            [],
        )

    def test_similarity_search_reports_a_metric_it_does_not_have(self):
        missing = missing_required_fields(
            "similarity_search", {"query": "hello", "metric": "jaccard"},
        )

        self.assertTrue(missing)
        self.assertIn("jaccard", missing[0])

    def test_unknown_node_type_has_no_requirements(self):
        self.assertEqual(missing_required_fields("save_code", {}), [])

    # --- Deep validation: a present-but-empty/garbage list must still be flagged.
    # (This is the exact shape of bug reported live: Gemini returned
    # aggregation_rules=[] or aggregation_rules=[{}], which is truthy at the
    # top level, so a naive "is this key present" check waved it through and
    # the node failed at run time with "Add at least one aggregation rule".)

    def test_aggregation_empty_rules_list_flagged(self):
        self.assertTrue(missing_required_fields("aggregation", {"aggregation_rules": []}))

    def test_aggregation_garbage_rule_entries_flagged(self):
        self.assertTrue(missing_required_fields("aggregation", {"aggregation_rules": [{}]}))

    def test_aggregation_rule_missing_column_flagged(self):
        self.assertTrue(
            missing_required_fields("aggregation", {"aggregation_rules": [{"operation": "sum"}]})
        )

    def test_aggregation_valid_rule_passes(self):
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "group_by": ["region"],
                },
            ),
            [],
        )

    def test_aggregation_pivot_mode_passes_without_aggregation_rules(self):
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {
                    "pivot_mode": True,
                    "pivot_rows": ["region"],
                    "pivot_values": ["quantity"],
                    "pivot_aggfunc": "sum",
                },
            ),
            [],
        )

    def test_aggregation_mode_pivot_alias_passes(self):
        # aggregate_dataframe honors aggregation_mode: "pivot" over pivot_mode,
        # so the validator has to read the branch the same way.
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_mode": "pivot",
                    "pivot_rows": ["region"],
                    "pivot_values": ["quantity"],
                },
            ),
            [],
        )

    # --- Reported live: an AI-generated "Pivot Sales" node stored
    # pivot_rows: ["region"] on top of default_form_data's pivot_mode: False,
    # with no pivot_values and no aggregation_rules. missing_required_fields
    # treated a truthy pivot_rows as proof of a complete pivot config without
    # checking the switch, so the node was reported ready and then failed the
    # workflow run with "Add at least one aggregation rule (column +
    # operation)" — raised by the group-by branch, which is what actually ran.

    def test_aggregation_pivot_rows_without_pivot_mode_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {**default_form_data("aggregation"), "pivot_rows": ["region"]},
            )
        )

    def test_aggregation_pivot_mode_without_values_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {"pivot_mode": True, "pivot_rows": ["region"]},
            )
        )

    def test_aggregation_pivot_mode_without_rows_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {"pivot_mode": True, "pivot_values": ["quantity"]},
            )
        )

    # --- Reported live: an AI-generated aggregation node had valid
    # aggregation_rules but no group_by, and the scheduled run failed at run
    # time with "Provide at least one group_by column, or use pivot mode /
    # time bucketing" — group_by presence wasn't checked at all.

    def test_aggregation_rules_without_group_by_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {"aggregation_rules": [{"column": "signups", "operation": "sum"}]},
            ),
        )

    def test_aggregation_rules_with_empty_group_by_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "group_by": [],
                },
            ),
        )

    def test_aggregation_rules_with_time_bucket_passes_without_group_by(self):
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "time_bucket_column": "created_at",
                    "time_bucket": "week",
                },
            ),
            [],
        )

    def test_aggregation_rules_with_time_bucket_column_only_flagged(self):
        # time_bucket_column without time_bucket doesn't satisfy the handler
        # (it raises "time_bucket requires time_bucket_column" the other way
        # around, but either alone still leaves no real grouping key).
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "time_bucket_column": "created_at",
                },
            ),
        )

    def test_filter_garbage_condition_flagged(self):
        self.assertTrue(missing_required_fields("filter", {"filter_pipeline": [{}]}))

    def test_filter_valid_condition_passes(self):
        self.assertEqual(
            missing_required_fields(
                "filter",
                {"filter_pipeline": [{"column": "x", "operator": "equals", "value": 1}]},
            ),
            [],
        )

    def test_merge_empty_join_key_lists_flagged(self):
        self.assertTrue(
            missing_required_fields("merge", {"join_keys": {"left": [], "right": []}})
        )

    def test_merge_valid_join_keys_passes(self):
        self.assertEqual(
            missing_required_fields(
                "merge", {"join_keys": {"left": ["id"], "right": ["id"]}}
            ),
            [],
        )

    def test_fuzzy_join_empty_match_keys_flagged(self):
        self.assertTrue(
            missing_required_fields("fuzzy_join", {"match_keys": {"left": [], "right": []}})
        )

    def test_fuzzy_join_valid_match_keys_passes(self):
        self.assertEqual(
            missing_required_fields(
                "fuzzy_join", {"match_keys": {"left": ["name"], "right": ["name"]}}
            ),
            [],
        )

    # --- cleaning/schema_editor: the default pipeline is every step present but
    # enabled=False — syntactically a full, present, truthy "cleaning_pipeline"
    # list, so it must be inspected for at least one enabled step rather than
    # just checked for presence, or an AI-generated node that never actually
    # turns anything on would pass silently.

    def test_cleaning_all_disabled_default_flagged(self):
        default_pipeline = [
            {"step": "duplicates", "enabled": False, "config": {"mode": "all", "subset_columns": []}},
            {"step": "missing_values", "enabled": False, "config": {"strategy": "fill_mean"}},
        ]
        self.assertTrue(
            missing_required_fields("cleaning", {"cleaning_pipeline": default_pipeline})
        )

    def test_cleaning_one_enabled_step_passes(self):
        pipeline = [
            {"step": "duplicates", "enabled": True, "config": {"mode": "all", "subset_columns": []}},
            {"step": "missing_values", "enabled": False, "config": {"strategy": "fill_mean"}},
        ]
        self.assertEqual(
            missing_required_fields("cleaning", {"cleaning_pipeline": pipeline}), []
        )

    def test_schema_editor_all_disabled_flagged(self):
        pipeline = [{"step": "rename", "enabled": False, "config": {"renames": []}}]
        self.assertTrue(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline})
        )

    def test_schema_editor_one_enabled_step_passes(self):
        pipeline = [{"step": "rename", "enabled": True, "config": {"renames": [{"from": "a", "to": "b"}]}}]
        self.assertEqual(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline}), []
        )

    def test_schema_editor_enabled_but_empty_step_flagged(self):
        # Enabled, but renames is empty — schema_editor.py's _compile_ui_step
        # returns None for this (silent no-op), not a raise, so it must be
        # caught the same way as an all-disabled pipeline.
        pipeline = [{"step": "rename", "enabled": True, "config": {"renames": []}}]
        self.assertTrue(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline})
        )

    def test_schema_editor_unknown_step_name_flagged(self):
        pipeline = [{"step": "not_a_real_step", "enabled": True, "config": {}}]
        self.assertTrue(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline})
        )

    # --- cleaning: an enabled duplicates step in subset mode with no columns
    # raises "Duplicate removal by column requires at least one column in
    # subset_columns" at run time — enabled alone isn't enough for this step.

    def test_cleaning_duplicates_subset_mode_without_columns_flagged(self):
        pipeline = [
            {"step": "duplicates", "enabled": True, "config": {"mode": "subset", "subset_columns": []}},
        ]
        self.assertTrue(
            missing_required_fields("cleaning", {"cleaning_pipeline": pipeline})
        )

    def test_cleaning_duplicates_subset_mode_with_columns_passes(self):
        pipeline = [
            {"step": "duplicates", "enabled": True, "config": {"mode": "subset", "subset_columns": ["email"]}},
        ]
        self.assertEqual(
            missing_required_fields("cleaning", {"cleaning_pipeline": pipeline}), []
        )

    # --- filter: gte/lte need a real value or filter.py raises 'Filter
    # operator "..." requires a value for column "..."'.

    def test_filter_gte_without_value_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "filter", {"filter_pipeline": [{"column": "age", "operator": "gte"}]}
            )
        )

    def test_filter_gte_with_blank_value_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "filter",
                {"filter_pipeline": [{"column": "age", "operator": "gte", "value": "  "}]},
            )
        )

    def test_filter_gte_with_value_passes(self):
        self.assertEqual(
            missing_required_fields(
                "filter",
                {"filter_pipeline": [{"column": "age", "operator": "gte", "value": 18}]},
            ),
            [],
        )

    def test_filter_contains_without_value_still_passes(self):
        # "contains" isn't a comparison op — filter.py doesn't require a
        # value for it the way it does for gte/lte.
        self.assertEqual(
            missing_required_fields(
                "filter", {"filter_pipeline": [{"column": "name", "operator": "contains"}]}
            ),
            [],
        )

    # --- condition_router: a valid condition with no branch wiring at all
    # raises "At least one branch must contain nodes." at run time.

    def test_condition_router_without_branches_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "condition_router", {"column": "score", "threshold": "50"}
            )
        )

    def test_condition_router_with_true_branch_passes(self):
        self.assertEqual(
            missing_required_fields(
                "condition_router",
                {"column": "score", "threshold": "50", "true_branch": ["n2"]},
            ),
            [],
        )

    # --- get_api / rest_api: an AI-created node can never already have a
    # browser-fetched `response`, so without execute_request the handlers
    # either raise (get_api) or silently no-op (rest_api) on the next run.

    def test_get_api_without_execute_request_flagged(self):
        self.assertTrue(missing_required_fields("get_api", {"url": "https://example.com"}))

    def test_get_api_with_execute_request_passes(self):
        self.assertEqual(
            missing_required_fields(
                "get_api", {"url": "https://example.com", "execute_request": True}
            ),
            [],
        )

    def test_rest_api_without_execute_request_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "rest_api", {"url": "https://example.com", "method": "POST"}
            )
        )

    def test_rest_api_with_execute_request_passes(self):
        self.assertEqual(
            missing_required_fields(
                "rest_api",
                {"url": "https://example.com", "method": "POST", "execute_request": True},
            ),
            [],
        )

    # --- time_series: canonical/AI-facing field is x_column, not the legacy
    # date_column alias — the hint has to name the field the Planner is
    # actually shown and told to fill in.

    def test_time_series_needs_x_column(self):
        self.assertEqual(
            missing_required_fields("time_series", {"y_columns": ["revenue"]}),
            ["x_column"],
        )

    def test_time_series_with_x_column_passes(self):
        self.assertEqual(
            missing_required_fields(
                "time_series", {"x_column": "date", "y_columns": ["revenue"]}
            ),
            [],
        )
