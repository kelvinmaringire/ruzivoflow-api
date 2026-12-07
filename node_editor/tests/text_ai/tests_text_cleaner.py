"""
Text Cleaner node.

Two things decide whether this node is right: what each operation does to a
string, and the order they run in. The order is invisible in the output and
the user cannot change it, so it is pinned here explicitly — several pairs
produce plausible-looking but wrong text if swapped, which is exactly the kind
of bug nobody notices until a model trained on the result underperforms.
"""
import io
import tempfile

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.documents.models import Document

from node_editor.dispatcher import get_reader_function
from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.parquet_io import (
    dataframe_to_parquet_buffer,
    get_parquet_collection,
)
from node_editor.utils.text_ai.text_cleaner import (
    EXECUTION_ORDER,
    STOPWORDS_EN,
    TextCleanerError,
    apply_text_cleaner,
    build_sample,
    clean_text,
    collapse_spaces,
    lowercase,
    normalize_unicode,
    normalize_whitespace,
    remove_emails,
    remove_emojis,
    remove_html,
    remove_punctuation,
    remove_special_characters,
    remove_stopwords,
    remove_urls,
    resolve_operations,
    resolve_output,
    resolve_stopwords,
    resolve_target_columns,
    strip_accents,
    text_cleaner,
    text_like_columns,
)

MEDIA_ROOT = tempfile.mkdtemp()

ALL_ON = {name: True for name in EXECUTION_ORDER}


# --------------------------------------------------------------------------- #
# The operations, one at a time
# --------------------------------------------------------------------------- #

class RemoveHtmlTests(SimpleTestCase):
    def test_tags_are_replaced_with_a_space_not_deleted(self):
        """Deleting them would run the words together: onetwo."""
        self.assertEqual(normalize_whitespace(remove_html("<p>one</p><p>two</p>")), "one two")

    def test_script_and_style_bodies_go_too(self):
        """Their content is code, not prose — stripping only the tags leaves it behind."""
        cleaned = remove_html("Hi <script>var evil = 1;</script><style>p{color:red}</style>there")

        self.assertNotIn("evil", cleaned)
        self.assertNotIn("color", cleaned)
        self.assertIn("Hi", cleaned)
        self.assertIn("there", cleaned)

    def test_comments_are_removed(self):
        self.assertNotIn("hidden", remove_html("visible<!-- hidden -->"))

    def test_entities_are_decoded(self):
        self.assertIn("&", remove_html("Tom &amp; Jerry"))

    def test_a_decoded_entity_is_not_re_eaten_as_a_tag(self):
        """Unescaping has to come last, or &lt;b&gt; would decode into a real
        tag and then be stripped along with the word it wraps."""
        self.assertIn("<b>", remove_html("literal &lt;b&gt;"))


class RemoveUrlsAndEmailsTests(SimpleTestCase):
    def test_http_https_ftp_and_bare_www_all_go(self):
        cleaned = remove_urls("a https://x.com b http://y.org c ftp://z.net d www.q.io e")

        self.assertEqual(normalize_whitespace(cleaned), "a b c d e")

    def test_the_surrounding_words_survive(self):
        self.assertEqual(
            normalize_whitespace(remove_urls("Visit https://example.com/a?b=1 today")),
            "Visit today",
        )

    def test_addresses_with_dots_and_plus_signs_go(self):
        cleaned = remove_emails("mail bob.smith+tag@sub.example.co.uk now")

        self.assertEqual(normalize_whitespace(cleaned), "mail now")

    def test_ordinary_text_with_no_address_is_untouched(self):
        self.assertEqual(remove_emails("priced at 50 @ each"), "priced at 50 @ each")


class RemoveEmojisTests(SimpleTestCase):
    def test_pictographs_go(self):
        self.assertEqual(normalize_whitespace(remove_emojis("Great \U0001f60d\U0001f44d")), "Great")

    def test_a_compound_emoji_with_joiners_goes_completely(self):
        """A family emoji is several code points glued by zero-width joiners;
        missing the joiners leaves invisible characters behind."""
        family = "\U0001f468‍\U0001f469‍\U0001f466"

        self.assertEqual(normalize_whitespace(remove_emojis(f"hi {family} there")), "hi there")

    def test_a_variation_selector_does_not_survive_its_emoji(self):
        self.assertEqual(normalize_whitespace(remove_emojis("love ❤️")), "love")

    def test_flags_go(self):
        self.assertEqual(normalize_whitespace(remove_emojis("go \U0001f1ff\U0001f1fc")), "go")

    def test_plain_text_arrows_are_left_for_the_special_characters_option(self):
        """U+2190-21FF is typography, not emoji — a different checkbox owns it."""
        self.assertIn("→", remove_emojis("left → right"))


class NormalizeAndAccentTests(SimpleTestCase):
    def test_full_width_letters_fold(self):
        self.assertEqual(normalize_unicode("Ｈｅｌｌｏ"), "Hello")

    def test_ligatures_fold(self):
        self.assertEqual(normalize_unicode("ﬁne"), "fine")

    def test_accents_are_stripped_to_the_base_letter(self):
        self.assertEqual(strip_accents("café naïve über"), "cafe naive uber")

    def test_lowercasing_is_plain(self):
        self.assertEqual(lowercase("MiXeD Case"), "mixed case")


class RemovePunctuationTests(SimpleTestCase):
    def test_punctuation_becomes_a_space(self):
        self.assertEqual(normalize_whitespace(remove_punctuation("Hey! Stop, now.")), "Hey Stop now")

    def test_a_contraction_is_closed_up_rather_than_split(self):
        """"don t" would leave a meaningless one-letter token downstream."""
        self.assertEqual(normalize_whitespace(remove_punctuation("don't stop")), "dont stop")

    def test_curly_apostrophes_are_handled_too(self):
        self.assertEqual(normalize_whitespace(remove_punctuation("don’t stop")), "dont stop")

    def test_smart_quotes_and_dashes_go(self):
        cleaned = normalize_whitespace(remove_punctuation("“quoted” — yes"))

        self.assertEqual(cleaned, "quoted yes")


class RemoveSpecialCharactersTests(SimpleTestCase):
    def test_currency_and_maths_symbols_go(self):
        cleaned = normalize_whitespace(remove_special_characters("Cost: $50 + 10%"))

        self.assertEqual(cleaned, "Cost 50 10")

    def test_digits_and_letters_survive(self):
        self.assertEqual(normalize_whitespace(remove_special_characters("abc 123")), "abc 123")

    def test_accented_and_non_latin_letters_are_kept(self):
        """They are letters. Stripping accents is a separate, opt-in choice."""
        cleaned = remove_special_characters("café 中文")

        self.assertIn("café", cleaned)
        self.assertIn("中文", cleaned)


class RemoveStopwordsTests(SimpleTestCase):
    def test_common_filler_words_go(self):
        self.assertEqual(
            remove_stopwords("this is a test of the system", STOPWORDS_EN),
            "test system",
        )

    def test_matching_ignores_case_so_it_works_without_lowercasing(self):
        """A sentence-initial "The" must match a lowercase stopword list."""
        self.assertEqual(remove_stopwords("The Quick Fox", STOPWORDS_EN), "Quick Fox")

    def test_contractions_without_their_apostrophe_are_covered(self):
        """Remove punctuation runs first, so the list has to hold "dont" too."""
        self.assertEqual(remove_stopwords("dont stop", STOPWORDS_EN), "stop")

    def test_extra_stopwords_are_added_to_the_builtin_list(self):
        stopwords = resolve_stopwords({"extra_stopwords": ["product", "Amazing"]})

        self.assertEqual(remove_stopwords("this product is amazing", stopwords), "")

    def test_extra_stopwords_accept_a_comma_separated_string(self):
        stopwords = resolve_stopwords({"extra_stopwords": "foo, bar"})

        self.assertEqual(remove_stopwords("foo baz bar", stopwords), "baz")


class WhitespaceTests(SimpleTestCase):
    def test_collapsing_spaces_keeps_line_breaks(self):
        self.assertEqual(collapse_spaces("too    many\nand\ttabs"), "too many\nand tabs")

    def test_collapsing_spaces_trims_the_end_of_each_line(self):
        self.assertEqual(collapse_spaces("one   \ntwo  "), "one\ntwo")

    def test_normalizing_whitespace_flattens_everything_to_one_line(self):
        self.assertEqual(normalize_whitespace("line one\n\n  line two\t\ttabbed  "),
                         "line one line two tabbed")


# --------------------------------------------------------------------------- #
# Order
# --------------------------------------------------------------------------- #

class ExecutionOrderTests(SimpleTestCase):
    def test_operations_run_in_the_fixed_order_not_the_order_given(self):
        listed_backwards = list(reversed(EXECUTION_ORDER))

        self.assertEqual(
            resolve_operations({"operations": listed_backwards}), list(EXECUTION_ORDER),
        )

    def test_html_is_removed_before_special_characters_strip_its_brackets(self):
        """The failure this ordering exists to prevent: with the two swapped,
        "<p>one</p>" loses its angle brackets first and the tag survives as a
        bare word, giving "p one p"."""
        cleaned = clean_text(
            "<p>one</p><p>two</p>",
            resolve_operations({
                "operations": ["remove_html", "remove_special_characters", "normalize_whitespace"],
            }),
            STOPWORDS_EN,
        )

        self.assertEqual(cleaned, "one two")

    def test_urls_are_removed_before_punctuation_shreds_them(self):
        """A URL is mostly punctuation; stripped first it becomes loose words."""
        cleaned = clean_text(
            "see https://example.com/page now",
            resolve_operations({
                "operations": ["remove_urls", "remove_punctuation", "normalize_whitespace"],
            }),
            STOPWORDS_EN,
        )

        self.assertEqual(cleaned, "see now")

    def test_lowercase_runs_before_stopwords_so_capitalised_fillers_match(self):
        cleaned = clean_text(
            "The Product Is Good",
            resolve_operations({"operations": ["lowercase", "remove_stopwords"]}),
            STOPWORDS_EN,
        )

        self.assertEqual(cleaned, "product good")


class ResolveOperationsTests(SimpleTestCase):
    def test_a_checkbox_map_keeps_only_the_ticked_ones(self):
        resolved = resolve_operations({"operations": {"lowercase": True, "remove_urls": False}})

        self.assertEqual(resolved, ["lowercase"])

    def test_a_plain_list_of_names_works_too(self):
        """An AI-written node sends the shorthand rather than the panel's map."""
        self.assertEqual(resolve_operations({"operations": ["lowercase"]}), ["lowercase"])

    def test_nothing_configured_is_no_operations(self):
        self.assertEqual(resolve_operations({}), [])

    def test_an_all_false_map_is_no_operations(self):
        self.assertEqual(resolve_operations({"operations": {n: False for n in EXECUTION_ORDER}}), [])

    def test_a_misspelled_operation_is_rejected_rather_than_ignored(self):
        """Silently dropping it would look exactly like the node not working."""
        with self.assertRaises(TextCleanerError) as ctx:
            resolve_operations({"operations": {"remove_url": True}})

        self.assertIn("remove_url", str(ctx.exception))

    def test_string_truthiness_from_a_form_post_is_understood(self):
        self.assertEqual(resolve_operations({"operations": {"lowercase": "true"}}), ["lowercase"])
        self.assertEqual(resolve_operations({"operations": {"lowercase": "false"}}), [])


class ResolveOutputTests(SimpleTestCase):
    def test_the_default_is_replacing_in_place(self):
        self.assertEqual(resolve_output({}), ("replace", "_clean"))

    def test_an_unknown_mode_falls_back_to_replace(self):
        self.assertEqual(resolve_output({"output_mode": "sideways"})[0], "replace")

    def test_a_custom_suffix_is_kept(self):
        self.assertEqual(
            resolve_output({"output_mode": "new_column", "output_suffix": "_tidy"}),
            ("new_column", "_tidy"),
        )


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

class ApplyTextCleanerTests(SimpleTestCase):
    def frame(self):
        return pd.DataFrame({
            "review": ["OMG!!! <b>GREAT</b> \U0001f60d", "Visit https://example.com now"],
            "rating": [5, 4],
        })

    def test_only_text_columns_are_cleaned(self):
        out, stats = apply_text_cleaner(self.frame(), {"operations": {"lowercase": True}})

        self.assertEqual(stats["columns_cleaned"], ["review"])
        self.assertEqual(list(out["rating"]), [5, 4])

    def test_text_like_columns_finds_the_string_columns(self):
        self.assertEqual(text_like_columns(self.frame()), ["review"])

    def test_replace_mode_overwrites_the_column(self):
        out, _ = apply_text_cleaner(self.frame(), {"operations": {"lowercase": True}})

        self.assertEqual(list(out.columns), ["review", "rating"])
        self.assertTrue(out["review"].iloc[0].startswith("omg"))

    def test_new_column_mode_keeps_the_original(self):
        out, stats = apply_text_cleaner(self.frame(), {
            "operations": {"lowercase": True},
            "output_mode": "new_column",
        })

        self.assertIn("review_clean", out.columns)
        self.assertIn("OMG", out["review"].iloc[0])
        self.assertTrue(out["review_clean"].iloc[0].startswith("omg"))
        self.assertEqual(stats["output_columns"], ["review_clean"])

    def test_a_custom_suffix_names_the_new_column(self):
        out, _ = apply_text_cleaner(self.frame(), {
            "operations": {"lowercase": True},
            "output_mode": "new_column",
            "output_suffix": "_tidy",
        })

        self.assertIn("review_tidy", out.columns)

    def test_naming_a_column_that_does_not_exist_is_an_error(self):
        """Usually an upstream rename — cleaning nothing would go unnoticed."""
        with self.assertRaises(TextCleanerError) as ctx:
            apply_text_cleaner(self.frame(), {
                "operations": {"lowercase": True},
                "text_columns": ["revieww"],
            })

        self.assertIn("revieww", str(ctx.exception))

    def test_nulls_stay_null_rather_than_becoming_the_string_nan(self):
        df = pd.DataFrame({"note": ["Hello", None]})

        out, _ = apply_text_cleaner(df, {"operations": {"lowercase": True}})

        self.assertIsNone(out["note"].iloc[1])

    def test_no_operations_leaves_the_text_alone(self):
        out, stats = apply_text_cleaner(self.frame(), {"operations": {}})

        self.assertEqual(stats["operations"], [])
        self.assertEqual(out["review"].iloc[0], self.frame()["review"].iloc[0])

    def test_the_character_counts_describe_what_was_removed(self):
        df = pd.DataFrame({"note": ["  padded   text  "]})

        _, stats = apply_text_cleaner(df, {"operations": {"normalize_whitespace": True}})

        self.assertEqual(stats["characters_before"], len("  padded   text  "))
        self.assertEqual(stats["characters_after"], len("padded text"))
        self.assertEqual(
            stats["characters_removed"],
            stats["characters_before"] - stats["characters_after"],
        )

    def test_a_frame_with_no_text_columns_is_reported_not_crashed(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3.5, 4.5]})

        out, stats = apply_text_cleaner(df, {"operations": ALL_ON})

        self.assertEqual(stats["columns_cleaned"], [])
        self.assertIn("message", stats)
        self.assertEqual(list(out.columns), ["a", "b"])

    def test_the_worked_example_from_the_docs(self):
        df = pd.DataFrame({"review": [
            "OMG!!! This product is AMAZING \U0001f60d\U0001f60d\nVisit https://example.com",
        ]})

        out, _ = apply_text_cleaner(df, {"operations": ALL_ON})

        self.assertEqual(out["review"].iloc[0], "omg product amazing visit")


class BuildSampleTests(SimpleTestCase):
    def test_the_sample_pairs_the_original_with_its_cleaned_form(self):
        df = pd.DataFrame({"review": ["HELLO THERE"]})
        out, stats = apply_text_cleaner(df, {"operations": {"lowercase": True}})

        sample = build_sample(df, out, stats)

        self.assertEqual(sample["column"], "review")
        self.assertEqual(sample["before"], "HELLO THERE")
        self.assertEqual(sample["after"], "hello there")

    def test_the_sample_skips_blank_rows_to_find_real_text(self):
        df = pd.DataFrame({"review": ["", "   ", "REAL TEXT"]})
        out, stats = apply_text_cleaner(df, {"operations": {"lowercase": True}})

        self.assertEqual(build_sample(df, out, stats)["before"], "REAL TEXT")

    def test_new_column_mode_still_pairs_the_right_two_columns(self):
        df = pd.DataFrame({"review": ["HELLO"]})
        out, stats = apply_text_cleaner(df, {
            "operations": {"lowercase": True}, "output_mode": "new_column",
        })

        sample = build_sample(df, out, stats)

        self.assertEqual((sample["before"], sample["after"]), ("HELLO", "hello"))

    def test_there_is_no_sample_when_nothing_was_cleaned(self):
        df = pd.DataFrame({"n": [1]})
        out, stats = apply_text_cleaner(df, {"operations": {"lowercase": True}})

        self.assertIsNone(build_sample(df, out, stats))


class TargetColumnTests(SimpleTestCase):
    def test_no_choice_means_every_text_column(self):
        df = pd.DataFrame({"a": ["x"], "b": ["y"], "n": [1]})

        self.assertEqual(resolve_target_columns(df, {}), ["a", "b"])

    def test_an_explicit_choice_is_honoured_including_a_numeric_column(self):
        df = pd.DataFrame({"a": ["x"], "n": [1]})

        self.assertEqual(resolve_target_columns(df, {"text_columns": ["a"]}), ["a"])

    def test_a_comma_separated_string_is_accepted(self):
        df = pd.DataFrame({"a": ["x"], "b": ["y"]})

        self.assertEqual(resolve_target_columns(df, {"text_columns": "a, b"}), ["a", "b"])


# --------------------------------------------------------------------------- #
# The node
# --------------------------------------------------------------------------- #

@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class TextCleanerNodeTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="cleaner", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.cleaner_node = Node.objects.create(
            name="Text Cleaner", category=self.category, html_id="text_cleaner",
            type="sourceTargetAnchor", order=2,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.cleaner_node,
            original_name="Text Cleaner", original_id="text_cleaner",
            name="Text Cleaner", html_id="cleaner1", type="sourceTargetAnchor",
        )

    def give_parent_data(self, df):
        """Write a parquet for the parent, the way a real upstream node would."""
        buffer = dataframe_to_parquet_buffer(df)
        doc = Document.objects.create(
            title=self.parent.html_id,
            file=ContentFile(buffer.read(), name=f"{self.parent.html_id}.parquet"),
            collection=get_parquet_collection(),
        )
        self.parent.response_data = {"parquet_file_id": doc.id}
        self.parent.save(update_fields=["response_data"])
        return doc

    def connect(self):
        Connection.objects.create(
            workflow=self.workflow, sourceId=self.parent.html_id,
            targetId=self.node_item.html_id,
        )
        self.node_item.refresh_from_db()

    def form_data(self, **extra):
        return {"node_item_id": self.node_item.id, **extra}

    def output_frame(self, result):
        doc = Document.objects.get(id=result["parquet_file_id"])
        with doc.file.open("rb") as handle:
            return pd.read_parquet(io.BytesIO(handle.read()))


class NodeExecutionTests(TextCleanerNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data(pd.DataFrame({
            "review": ["OMG!!! <b>GREAT</b> \U0001f60d", "Visit https://example.com now"],
        }))
        self.connect()

    def test_the_node_cleans_its_parents_text(self):
        result = text_cleaner(self.form_data(operations=ALL_ON))

        frame = self.output_frame(result)
        self.assertEqual(frame["review"].iloc[0], "omg great")

    def test_the_result_reports_what_it_did(self):
        result = text_cleaner(self.form_data(operations={"lowercase": True}))

        self.assertEqual(result["clean_stats"]["operations"], ["lowercase"])
        self.assertEqual(result["clean_stats"]["columns_cleaned"], ["review"])

    def test_a_before_and_after_sample_comes_back_for_the_panel(self):
        result = text_cleaner(self.form_data(operations={"lowercase": True}))

        self.assertIn("OMG", result["sample"]["before"])
        self.assertIn("omg", result["sample"]["after"])

    def test_the_available_text_columns_are_reported_for_the_picker(self):
        result = text_cleaner(self.form_data(operations={"lowercase": True}))

        self.assertEqual(result["text_columns_available"], ["review"])

    def test_a_parquet_is_written_for_the_next_node(self):
        result = text_cleaner(self.form_data(operations={"lowercase": True}))

        doc = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(doc.title, self.node_item.html_id)
        self.assertEqual(doc.collection.name, "Parquet")

    def test_re_running_reuses_the_same_document(self):
        first = text_cleaner(self.form_data(operations={"lowercase": True}))
        second = text_cleaner(self.form_data(operations={"lowercase": True}))

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])

    def test_the_input_data_is_never_modified(self):
        """Cleaning has no undo, so the upstream frame has to stay intact."""
        text_cleaner(self.form_data(operations=ALL_ON))

        parent_doc = Document.objects.get(id=self.parent.response_data["parquet_file_id"])
        with parent_doc.file.open("rb") as handle:
            original = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertIn("OMG", original["review"].iloc[0])

    def test_an_unknown_operation_fails_the_node_with_a_readable_message(self):
        with self.assertRaises(TextCleanerError) as ctx:
            text_cleaner(self.form_data(operations={"remove_url": True}))

        self.assertIn("Unknown cleaning operation", str(ctx.exception))


class NodeWiringTests(TextCleanerNodeTestCase):
    def test_a_node_with_no_parent_says_so(self):
        with self.assertRaises(TextCleanerError) as ctx:
            text_cleaner(self.form_data(operations={"lowercase": True}))

        self.assertIn("Connect this node", str(ctx.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(TextCleanerError) as ctx:
            text_cleaner(self.form_data(operations={"lowercase": True}))

        self.assertIn("Run the parent node first", str(ctx.exception))

    def test_connecting_copies_the_parent_frame_through(self):
        """So the panel can offer real column names before anything is configured."""
        self.give_parent_data(pd.DataFrame({"review": ["Hello"], "score": [1]}))

        self.connect()

        response = self.node_item.response_data
        self.assertEqual(response["stats"]["column_names"], ["review", "score"])
        self.assertEqual(response["text_columns_available"], ["review"])

    def test_the_node_is_registered_in_the_dispatcher(self):
        self.assertIs(get_reader_function("text_cleaner"), text_cleaner)

    def test_the_runner_executes_it_against_its_parents_output(self):
        """Started at the cleaner, so the run exercises this node rather than
        the unconfigured Text Loader above it — the same path the editor uses
        to resume a workflow from a chosen node. A missing dispatcher entry
        would silently downgrade it to 'skipped' instead of failing."""
        from node_editor.run_workflow.runner import run_workflow as run

        self.give_parent_data(pd.DataFrame({"review": ["LOUD TEXT"]}))
        self.connect()
        self.node_item.formData = {"operations": {"lowercase": True}}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.assertEqual(
            [log["status"] for log in workflow_run.node_logs], ["success"],
        )
        self.node_item.refresh_from_db()
        frame = self.output_frame(self.node_item.response_data)
        self.assertEqual(frame["review"].iloc[0], "loud text")
