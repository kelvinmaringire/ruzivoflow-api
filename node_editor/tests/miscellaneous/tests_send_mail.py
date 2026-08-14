"""
Coverage for the send_mail node: what actually leaves the building.

Nothing here touches Google. The transport is patched at
``gmail.send_message``, and what the tests assert on is the EmailMessage the
node handed it — recipients, headers, body parts, the attachment's bytes and
filename. That is the whole contract of a delivery node: given this canvas and
this config, exactly this message goes out to exactly these people.

The guard tests carry more weight here than on any other node. Every panel save
runs this handler, and there is no undo on a delivered email, so
"execute_send unset means nothing is sent" is pinned from several directions
rather than once.
"""
import io
import shutil
import tempfile
from unittest.mock import patch

import pandas as pd
from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file
from wagtail.models import Collection

from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.data.save_file import DATA_DOCUMENTS_COLLECTION_ID
from node_editor.utils.mail import gmail
from node_editor.utils.miscellaneous.send_mail import (
    build_bodies,
    normalize_attachment_format,
    resolve_file_stem,
    send_mail,
    serialize_table,
)

_LOADER = "node_editor.utils.miscellaneous.python_code.node._load_input_dataframe"
_SEND = "node_editor.utils.mail.gmail.send_message"
_ALIAS = "node_editor.utils.mail.gmail.verify_sender_alias"


# ==========================================================================
# Pure form-data handling — no database, no node
# ==========================================================================

class SendMailFormValidationTestCase(SimpleTestCase):
    def test_attachment_format_defaults_to_csv(self):
        self.assertEqual(normalize_attachment_format(None), "csv")
        self.assertEqual(normalize_attachment_format(""), "csv")

    def test_excel_aliases_are_accepted(self):
        self.assertEqual(normalize_attachment_format("XLSX"), "excel")
        self.assertEqual(normalize_attachment_format(" xls "), "excel")

    def test_unknown_attachment_format_raises(self):
        with self.assertRaises(ValueError):
            normalize_attachment_format("parquet")

    def test_node_item_id_is_required(self):
        with self.assertRaises(ValueError):
            send_mail({"execute_send": True, "to": "a@b.com", "subject": "Hi"})

    def test_without_execute_send_nothing_is_sent(self):
        """
        The guard that matters most. Every panel save runs this handler, so
        without the explicit flag it must not look at the upstream data, not
        build a message, and above all not call the transport — it just keeps
        whatever result the node already had.
        """
        with patch(_SEND) as send:
            result = send_mail({
                "node_item_id": 1,
                "to": "someone@example.com",
                "subject": "Q1 numbers",
                "body": "Here you go.",
            })
        self.assertEqual(result, {"preserve_previous_output": True})
        send.assert_not_called()

    def test_the_guard_holds_even_when_everything_else_is_configured(self):
        """A fully valid config is still not an instruction to send."""
        with patch(_SEND) as send:
            send_mail({
                "node_item_id": 1,
                "to": "a@b.com",
                "cc": "c@d.com",
                "subject": "Ready",
                "attach_output": True,
                "attachment_format": "excel",
                "execute_send": False,
            })
        send.assert_not_called()


class RecipientParsingTestCase(SimpleTestCase):
    def test_a_single_address_parses(self):
        self.assertEqual(gmail.parse_recipients("a@b.com"), ["a@b.com"])

    def test_commas_semicolons_and_newlines_all_separate(self):
        parsed = gmail.parse_recipients("a@b.com, c@d.com; e@f.com\ng@h.com")
        self.assertEqual(parsed, ["a@b.com", "c@d.com", "e@f.com", "g@h.com"])

    def test_a_list_is_accepted_as_well_as_a_string(self):
        """The panel sends one text field; the AI assistant tends to send a list."""
        self.assertEqual(
            gmail.parse_recipients(["a@b.com", "c@d.com"]),
            ["a@b.com", "c@d.com"],
        )

    def test_display_names_are_dropped(self):
        self.assertEqual(gmail.parse_recipients("Ada <ada@b.com>"), ["ada@b.com"])

    def test_duplicates_are_collapsed_case_insensitively(self):
        self.assertEqual(
            gmail.parse_recipients("a@b.com, A@B.com, a@b.com"),
            ["a@b.com"],
        )

    def test_empty_input_is_an_empty_list(self):
        for value in (None, "", "  ", [], ",,"):
            with self.subTest(value=value):
                self.assertEqual(gmail.parse_recipients(value), [])

    def test_an_address_without_a_domain_dot_is_rejected(self):
        with self.assertRaises(ValueError):
            gmail.validate_recipients(["nope@localhost"])

    def test_a_bare_word_is_rejected(self):
        with self.assertRaises(ValueError):
            gmail.validate_recipients(["marketing"])

    def test_the_field_name_appears_in_the_error(self):
        with self.assertRaisesMessage(ValueError, "Bcc"):
            gmail.validate_recipients(["bad"], field="Bcc")


class MessageHeaderTestCase(SimpleTestCase):
    """The no-reply identity, which is the point of the whole transport."""

    def _message(self, **kwargs):
        defaults = {
            "to": ["someone@example.com"],
            "subject": "Q1 numbers",
            "body_text": "Body",
        }
        defaults.update(kwargs)
        return gmail.build_message(**defaults)

    def test_from_is_the_no_reply_address_not_the_gmail_account(self):
        message = self._message()
        self.assertIn(gmail.DEFAULT_FROM_ADDRESS, message["From"])
        self.assertNotIn(gmail.DEFAULT_SENDER, message["From"])

    def test_reply_to_points_back_at_the_no_reply_address(self):
        """
        Reply-To wins over From in every mail client's Reply button, so a
        recipient who replies anyway must still land on the unmonitored
        mailbox rather than in a personal inbox.
        """
        message = self._message()
        self.assertIn(gmail.DEFAULT_FROM_ADDRESS, message["Reply-To"])
        self.assertNotIn(gmail.DEFAULT_SENDER, message["Reply-To"])

    def test_auto_reply_suppression_headers_are_set(self):
        message = self._message()
        self.assertEqual(message["Auto-Submitted"], "auto-generated")
        self.assertEqual(message["X-Auto-Response-Suppress"], "All")

    def test_cc_and_bcc_are_set_when_present(self):
        message = self._message(cc=["c@d.com"], bcc=["e@f.com"])
        self.assertEqual(message["Cc"], "c@d.com")
        self.assertEqual(message["Bcc"], "e@f.com")

    def test_cc_and_bcc_headers_are_absent_when_empty(self):
        message = self._message()
        self.assertIsNone(message["Cc"])
        self.assertIsNone(message["Bcc"])

    def test_an_oversized_message_is_refused_before_the_request(self):
        big = b"x" * (gmail.MAX_MESSAGE_BYTES + 1024)
        message = self._message(
            attachments=[{"filename": "big.csv", "content": big, "mime_type": "text/csv"}],
        )
        with patch("node_editor.utils.mail.gmail._authorized_post") as post:
            with self.assertRaisesMessage(gmail.GmailError, "over Gmail's"):
                gmail.send_message(message)
        post.assert_not_called()


class BodyCompositionTestCase(TestCase):
    """
    TestCase rather than SimpleTestCase because the signature reads
    FooterSettings. No row exists in a fresh test database, which is the
    fallback path these assertions actually exercise: the built-in contact
    details, identical to the site footer's own defaults.
    """

    def test_the_signature_is_appended_to_both_halves(self):
        text, html = build_bodies("Here are the numbers.", None)
        self.assertIn("Here are the numbers.", text)
        self.assertIn("Here are the numbers.", html)
        for body in (text, html):
            with self.subTest(body=body[:20]):
                self.assertIn("do not reply", body.lower())
                self.assertIn("Ruzivoflow", body)

    def test_the_attachment_is_named_in_the_body(self):
        text, html = build_bodies("See attached.", {"filename": "q1.csv"})
        self.assertIn("q1.csv", text)
        self.assertIn("q1.csv", html)

    def test_an_empty_message_still_gets_a_signature(self):
        text, html = build_bodies("", None)
        self.assertIn("Ruzivoflow", text)
        self.assertIn("Ruzivoflow", html)

    def test_the_user_message_is_escaped_in_the_html_half(self):
        """
        The message is the user's text, not their markup. Left unescaped it
        would inject arbitrary HTML into mail we send on their behalf.
        """
        _, html = build_bodies("5 < 10 & <b>bold</b>", None)
        self.assertNotIn("<b>bold</b>", html)
        self.assertIn("&lt;b&gt;bold&lt;/b&gt;", html)
        self.assertIn("&amp;", html)


class TableSerializationTestCase(SimpleTestCase):
    FRAME = pd.DataFrame([{"region": "North", "signups": 10}])

    def test_csv_round_trips(self):
        attachment = serialize_table(self.FRAME, "csv", "signups")
        self.assertEqual(attachment["filename"], "signups.csv")
        self.assertEqual(attachment["mime_type"], "text/csv")
        restored = pd.read_csv(io.BytesIO(attachment["content"]))
        pd.testing.assert_frame_equal(restored, self.FRAME)

    def test_json_round_trips(self):
        attachment = serialize_table(self.FRAME, "json", "signups")
        self.assertEqual(attachment["filename"], "signups.json")
        restored = pd.read_json(io.BytesIO(attachment["content"]))
        pd.testing.assert_frame_equal(restored, self.FRAME)

    def test_excel_round_trips(self):
        attachment = serialize_table(self.FRAME, "excel", "signups")
        self.assertEqual(attachment["filename"], "signups.xlsx")
        restored = pd.read_excel(io.BytesIO(attachment["content"]))
        pd.testing.assert_frame_equal(restored, self.FRAME)


class AttachmentNameTestCase(SimpleTestCase):
    class _Node:
        html_id = "mail1"

    def test_a_configured_name_is_used(self):
        self.assertEqual(
            resolve_file_stem({"attachment_name": "q1-signups"}, self._Node()),
            "q1-signups",
        )

    def test_an_extension_is_stripped_rather_than_doubled(self):
        self.assertEqual(
            resolve_file_stem({"attachment_name": "signups.csv"}, self._Node()),
            "signups",
        )

    def test_spaces_become_underscores_and_punctuation_is_dropped(self):
        self.assertEqual(
            resolve_file_stem({"attachment_name": "Q1 signups (final)!"}, self._Node()),
            "Q1_signups_final",
        )

    def test_it_falls_back_to_the_node_id(self):
        self.assertEqual(resolve_file_stem({}, self._Node()), "mail1")


# ==========================================================================
# The node on a real canvas
# ==========================================================================

@override_settings(MEDIA_ROOT=tempfile.mkdtemp(prefix="send-mail-tests-"))
class SendMailNodeTestCase(TestCase):
    """
    MEDIA_ROOT is redirected to a temp directory for the same reason as the
    other node tests: the test database is thrown away, but the parquet and
    report Documents these nodes write go through to the real filesystem.
    """

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(settings.MEDIA_ROOT, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        self.user = User.objects.create_user(username="mailuser", password="pass")
        self.icon_image = Image.objects.create(
            title="Icon", file=get_test_image_file(filename="icon.jpg")
        )
        self.category = NodeCategory.objects.create(
            name="Miscellaneous", icon="fa-envelope", header_class="bg-misc"
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")

        self.upstream_frame = pd.DataFrame(
            [
                {"region": "North", "signups": 10},
                {"region": "South", "signups": 20},
            ]
        )
        self.mail_item = self._node_item("Send Mail", "send_mail", "mail1")
        # Same fixture as tests_report: the Data documents collection is
        # created by a data migration the test database does not carry.
        Collection.objects.filter(id=DATA_DOCUMENTS_COLLECTION_ID).first() or self._make_collection()

    def _make_collection(self):
        root = Collection.get_first_root_node()
        collection = root.add_child(name="Data documents")
        Collection.objects.filter(pk=collection.pk).update(id=DATA_DOCUMENTS_COLLECTION_ID)
        return Collection.objects.get(id=DATA_DOCUMENTS_COLLECTION_ID)

    def _node_item(self, name, html_id_type, html_id, **kwargs):
        node_type, _ = Node.objects.get_or_create(
            html_id=html_id_type,
            defaults={
                "name": name, "category": self.category, "type": "misc",
                "icon": self.icon_image, "order": 1,
            },
        )
        return NodeItem.objects.create(
            workflow=self.workflow,
            node=node_type,
            original_name=name,
            original_id=html_id_type,
            name=name,
            html_id=html_id,
            type="misc",
            icon=self.icon_image,
            **kwargs,
        )

    def _form_data(self, **overrides):
        form_data = {
            "node_item_id": self.mail_item.id,
            "execute_send": True,
            "to": "client@example.com",
            "subject": "Q1 numbers",
            "body": "Here are this quarter's numbers.",
        }
        form_data.update(overrides)
        return form_data

    def _send(self, *, frame=None, **overrides):
        """Run the node with the transport patched; return (result, message)."""
        sent = {}

        def fake_send(message):
            sent["message"] = message
            return {"message_id": "abc123", "thread_id": "t1", "size_bytes": 4096}

        loader_result = (self.upstream_frame if frame is None else frame, None)
        with patch(_SEND, side_effect=fake_send), \
                patch(_ALIAS, return_value={"ok": True, "detail": ""}), \
                patch(_LOADER, return_value=loader_result):
            result = send_mail(self._form_data(**overrides))
        return result, sent.get("message")

    # -- table attachments -------------------------------------------------

    def test_a_table_upstream_is_attached_as_csv_by_default(self):
        parent = self._node_item("Aggregation", "aggregation", "agg1")
        self.mail_item.parent = parent
        self.mail_item.save(update_fields=["parent"])

        result, message = self._send()

        self.assertTrue(result["sent"])
        self.assertEqual(result["attachment_kind"], "table")
        self.assertEqual(result["attachment_name"], "mail1.csv")

        attachments = list(message.iter_attachments())
        self.assertEqual(len(attachments), 1)
        restored = pd.read_csv(io.BytesIO(attachments[0].get_payload(decode=True)))
        pd.testing.assert_frame_equal(restored, self.upstream_frame)

    def test_the_chosen_format_is_what_is_attached(self):
        parent = self._node_item("Aggregation", "aggregation", "agg2")
        self.mail_item.parent = parent
        self.mail_item.save(update_fields=["parent"])

        result, message = self._send(attachment_format="excel", attachment_name="signups")

        self.assertEqual(result["attachment_name"], "signups.xlsx")
        attachment = next(message.iter_attachments())
        restored = pd.read_excel(io.BytesIO(attachment.get_payload(decode=True)))
        pd.testing.assert_frame_equal(restored, self.upstream_frame)

    def test_the_upstream_table_is_passed_through_as_this_node_s_output(self):
        """
        Send Mail sits mid-pipeline: what comes out is what went in, so a
        Save File wired after it still exports the data, not a receipt.
        """
        parent = self._node_item("Aggregation", "aggregation", "agg3")
        self.mail_item.parent = parent
        self.mail_item.save(update_fields=["parent"])

        result, _ = self._send()

        self.assertEqual(result["stats"]["rows"], 2)
        self.assertEqual(result["stats"]["column_names"], ["region", "signups"])
        self.assertIsNotNone(result["parquet_file_id"])

    def test_an_empty_upstream_table_is_refused_rather_than_mailed(self):
        parent = self._node_item("Filter", "filter", "flt1")
        self.mail_item.parent = parent
        self.mail_item.save(update_fields=["parent"])

        with self.assertRaisesMessage(ValueError, "empty"):
            self._send(frame=pd.DataFrame())

    # -- report attachments ------------------------------------------------

    def _report_parent(self, html_id="rep1", filename="q1_review.pdf"):
        collection = Collection.objects.get(id=DATA_DOCUMENTS_COLLECTION_ID)
        document = Document.objects.create(
            title="q1_review",
            file=ContentFile(b"%PDF-1.4 fake report", name=filename),
            collection=collection,
        )
        parent = self._node_item(
            "Report", "report", html_id,
            response_data={"file_id": document.id, "file_name": "q1_review", "format": "pdf"},
        )
        self.mail_item.parent = parent
        self.mail_item.save(update_fields=["parent"])
        return parent, document

    def test_a_report_upstream_is_attached_as_the_generated_file(self):
        self._report_parent()

        result, message = self._send()

        self.assertEqual(result["attachment_kind"], "report")
        attachment = next(message.iter_attachments())
        self.assertEqual(attachment.get_filename(), "q1_review.pdf")
        self.assertEqual(attachment.get_content_type(), "application/pdf")
        self.assertEqual(attachment.get_payload(decode=True), b"%PDF-1.4 fake report")

    def test_the_attachment_format_is_ignored_for_a_report(self):
        """A rendered PDF is not re-serialized as a spreadsheet on request."""
        self._report_parent()

        result, message = self._send(attachment_format="excel")

        self.assertEqual(result["attachment_name"], "q1_review.pdf")
        self.assertEqual(next(message.iter_attachments()).get_content_type(), "application/pdf")

    def test_the_attachment_keeps_the_name_the_user_chose(self):
        """
        Django's storage suffixes a colliding upload ("q1_review_ff3ZQxz.pdf"),
        which is what a regenerated report lands as on disk. The recipient
        should still see the file name configured on the Report node.
        """
        self._report_parent(html_id="rep11", filename="q1_review.pdf")
        # Force the collision the second save of a report actually produces.
        collection = Collection.objects.get(id=DATA_DOCUMENTS_COLLECTION_ID)
        Document.objects.create(
            title="decoy",
            file=ContentFile(b"other", name="q1_review.pdf"),
            collection=collection,
        )

        result, message = self._send()

        self.assertEqual(result["attachment_name"], "q1_review.pdf")
        self.assertEqual(next(message.iter_attachments()).get_filename(), "q1_review.pdf")

    def test_a_report_that_has_not_been_generated_yet_is_refused(self):
        parent = self._node_item("Report", "report", "rep2", response_data={})
        self.mail_item.parent = parent
        self.mail_item.save(update_fields=["parent"])

        with self.assertRaisesMessage(ValueError, "Generate report"):
            self._send()

    def test_a_report_send_outputs_a_delivery_receipt(self):
        """
        There is no table to pass through, so the node publishes one row about
        the send — which is what makes Report -> Send Mail -> Save File a log.
        """
        self._report_parent(html_id="rep3")

        result, _ = self._send()

        self.assertEqual(result["stats"]["rows"], 1)
        self.assertIn("subject", result["stats"]["column_names"])
        self.assertIn("message_id", result["stats"]["column_names"])

    # -- addressing and message content ------------------------------------

    def test_recipients_reach_the_message_in_every_field(self):
        self._report_parent(html_id="rep4")

        result, message = self._send(
            to="a@example.com, b@example.com",
            cc="c@example.com",
            bcc="d@example.com",
        )

        self.assertEqual(result["to"], ["a@example.com", "b@example.com"])
        self.assertEqual(message["To"], "a@example.com, b@example.com")
        self.assertEqual(message["Cc"], "c@example.com")
        self.assertEqual(message["Bcc"], "d@example.com")

    def test_a_missing_recipient_is_refused(self):
        with self.assertRaisesMessage(ValueError, "recipient"):
            self._send(to="")

    def test_an_invalid_recipient_is_refused_before_sending(self):
        with patch(_SEND) as send:
            with self.assertRaises(ValueError):
                send_mail(self._form_data(to="not-an-address"))
        send.assert_not_called()

    def test_a_missing_subject_is_refused(self):
        with self.assertRaisesMessage(ValueError, "Subject"):
            self._send(subject="  ")

    def test_a_multiline_subject_is_folded_to_one_line(self):
        """
        A newline in a header would let a pasted subject inject further
        headers — a Bcc, say — into the message we send.
        """
        self._report_parent(html_id="rep5")

        _, message = self._send(subject="Q1 numbers\nBcc: sneaky@example.com")

        self.assertNotIn("\n", message["Subject"])
        self.assertEqual(message["Bcc"], None)

    def test_the_signature_reaches_the_delivered_body(self):
        self._report_parent(html_id="rep6")

        _, message = self._send()

        body = message.get_body(preferencelist=("plain",)).get_content()
        self.assertIn("do not reply", body.lower())
        self.assertIn("ruzivoflow", body.lower())

    def test_both_a_plain_and_an_html_part_are_sent(self):
        self._report_parent(html_id="rep7")

        _, message = self._send()

        self.assertIsNotNone(message.get_body(preferencelist=("plain",)))
        self.assertIsNotNone(message.get_body(preferencelist=("html",)))

    # -- no attachment -----------------------------------------------------

    def test_the_attachment_can_be_turned_off_for_a_plain_notification(self):
        parent = self._node_item("Aggregation", "aggregation", "agg4")
        self.mail_item.parent = parent
        self.mail_item.save(update_fields=["parent"])

        result, message = self._send(attach_output=False)

        self.assertEqual(result["attachment_kind"], "none")
        self.assertEqual(list(message.iter_attachments()), [])

    def test_an_unconnected_node_asked_to_attach_says_what_to_connect(self):
        with self.assertRaisesMessage(ValueError, "Connect a Report or a table"):
            self._send()

    # -- failures ----------------------------------------------------------

    def test_a_transport_failure_surfaces_on_the_node_not_as_a_crash(self):
        """
        A bad address or an expired token is the user's to fix — it belongs
        inline on the node, like write_sql's connection errors, rather than
        aborting the whole workflow run around it.
        """
        self._report_parent(html_id="rep8")

        with patch(_SEND, side_effect=gmail.GmailError("Recipient address rejected")), \
                patch(_ALIAS, return_value={"ok": True}):
            result = send_mail(self._form_data())

        self.assertEqual(result["pipeline_status"], "error")
        self.assertIn("rejected", result["message"])

    def test_an_unverified_sender_alias_warns_without_failing_the_send(self):
        """
        The alias only affects what recipients SEE. The mail went out, so the
        node reports success with a warning rather than an error.
        """
        self._report_parent(html_id="rep9")

        alias = {"ok": False, "detail": "noreply@ruzivoflow.com is not a send-as alias"}
        with patch(_SEND, return_value={"message_id": "x", "size_bytes": 10}), \
                patch(_ALIAS, return_value=alias):
            result = send_mail(self._form_data())

        self.assertTrue(result["sent"])
        self.assertIn("send-as alias", result["sender_warning"])

    def test_a_verified_alias_leaves_no_warning(self):
        self._report_parent(html_id="rep10")

        result, _ = self._send()

        self.assertNotIn("sender_warning", result)


class SenderAliasTestCase(SimpleTestCase):
    """The check that catches recipients seeing the raw Gmail address."""

    def test_an_unlisted_alias_is_reported_as_not_ok(self):
        with patch(
            "node_editor.utils.mail.gmail._authorized_request"
        ) as request:
            request.return_value.json.return_value = {
                "sendAs": [{"sendAsEmail": "ringazm@gmail.com", "isPrimary": True}]
            }
            status = gmail.verify_sender_alias()

        self.assertIs(status["ok"], False)
        self.assertIn("rewrite the From header", status["detail"])

    def test_a_verified_alias_is_ok(self):
        with patch(
            "node_editor.utils.mail.gmail._authorized_request"
        ) as request:
            request.return_value.json.return_value = {
                "sendAs": [
                    {"sendAsEmail": "ringazm@gmail.com", "isPrimary": True},
                    {
                        "sendAsEmail": gmail.DEFAULT_FROM_ADDRESS,
                        "verificationStatus": "accepted",
                    },
                ]
            }
            status = gmail.verify_sender_alias()

        self.assertIs(status["ok"], True)

    def test_a_registered_but_unconfirmed_alias_is_reported_as_not_ok(self):
        with patch(
            "node_editor.utils.mail.gmail._authorized_request"
        ) as request:
            request.return_value.json.return_value = {
                "sendAs": [
                    {
                        "sendAsEmail": gmail.DEFAULT_FROM_ADDRESS,
                        "verificationStatus": "pending",
                    },
                ]
            }
            status = gmail.verify_sender_alias()

        self.assertIs(status["ok"], False)
        self.assertIn("not verified", status["detail"])

    def test_being_unable_to_check_is_unknown_rather_than_a_failure(self):
        """
        A refresh token minted before the settings scope existed cannot read
        the alias list. Not being able to check is not evidence of a problem.
        """
        with patch(
            "node_editor.utils.mail.gmail._authorized_request",
            side_effect=gmail.GmailError("insufficient scope"),
        ):
            status = gmail.verify_sender_alias()

        self.assertIsNone(status["ok"])


class GmailConfigurationTestCase(SimpleTestCase):
    def setUp(self):
        gmail.reset_token_cache()

    def tearDown(self):
        gmail.reset_token_cache()

    def test_a_missing_refresh_token_names_what_to_do(self):
        with patch.dict(
            "os.environ",
            {"GMAIL_CLIENT_ID": "id", "GMAIL_CLIENT_SECRET": "secret", "GMAIL_REFRESH_TOKEN": ""},
        ):
            with self.assertRaisesMessage(gmail.GmailError, "gmail_authorize"):
                gmail.access_token()

    def test_a_revoked_token_is_reported_as_needing_re_authorization(self):
        response = type(
            "R", (), {
                "status_code": 400,
                "json": lambda self: {"error": "invalid_grant"},
                "text": "invalid_grant",
                "content": b"{}",
            },
        )()
        with patch.dict(
            "os.environ",
            {"GMAIL_CLIENT_ID": "id", "GMAIL_CLIENT_SECRET": "s", "GMAIL_REFRESH_TOKEN": "r"},
        ), patch("requests.post", return_value=response):
            with self.assertRaisesMessage(gmail.GmailError, "no longer valid"):
                gmail.access_token()
