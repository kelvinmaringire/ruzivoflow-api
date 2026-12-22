"""
POST /api/node_editor/docs_search/: retrieval over the documentation RAG.

The Gemini embedding call and the pgvector query are mocked out (``retrieve``),
so these tests pin down the HTTP contract (auth, validation, response shape,
error mapping) without network access or an index. The chunker is pure Python
and is tested directly. Indexing and retrieval run against the test database
with fake embeddings.
"""
import contextlib
import io
import tempfile
from pathlib import Path
from unittest import mock

from asgiref.sync import sync_to_async
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.db import OperationalError
from django.test import SimpleTestCase, TestCase
from google.genai import errors as genai_errors
from rest_framework.test import APIClient

from node_editor.ai_assistant.RAG.ingest import chunk_document, run, split_front_matter
from node_editor.ai_assistant.RAG.retrieve import DocsRetriever, Result, retrieve
from node_editor.models import RagChunk, RagDocument

URL = "/api/node_editor/docs_search/"
RETRIEVE = "node_editor.ai_assistant.RAG.retrieve.retrieve"


def _result(similarity=0.62, source="node-reference/filter.md", heading="Filter > Settings"):
    return Result(
        title="Filter", heading=heading, content="Keep only the rows that match.",
        url="http://testserver/documentation/node-reference/filter/#settings",
        source_path=source, doc_type="node", category="Data", score=0.03, similarity=similarity,
    )


class DocsSearchEndpointTests(TestCase):
    def setUp(self):
        cache.clear()  # throttle history
        self.client = APIClient()
        self.user = get_user_model().objects.create_user(username="reader", password="pass12345")
        self.client.force_authenticate(self.user)

    def test_requires_authentication(self):
        response = APIClient().post(URL, {"question": "filter rows"}, format="json")
        self.assertEqual(response.status_code, 401)

    def test_question_is_required(self):
        response = self.client.post(URL, {}, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("question", response.json())

    def test_k_is_bounded(self):
        response = self.client.post(URL, {"question": "filter", "k": 50}, format="json")
        self.assertEqual(response.status_code, 400)

    def test_returns_extractive_answer_and_ranked_results(self):
        hits = [_result(), _result(heading="Filter > Tips"), _result(source="tutorials/first-pipeline.md")]
        with mock.patch(RETRIEVE, return_value=hits) as retrieve:
            response = self.client.post(URL, {"question": "How do I filter customers older than 18?", "k": 3}, format="json")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["found"])
        self.assertIn("**Filter**", body["answer"])
        self.assertEqual(len(body["results"]), 3)
        self.assertEqual(body["results"][0]["heading"], "Filter > Settings")
        # one embedding call per request, links on the requesting host, no slow retries
        retrieve.assert_called_once()
        _, kwargs = retrieve.call_args
        self.assertEqual(kwargs["k"], 3)
        self.assertEqual(kwargs["base_url"], "http://testserver")
        self.assertEqual(kwargs["retries"], 1)

    def test_weak_matches_report_not_found(self):
        with mock.patch(RETRIEVE, return_value=[_result(similarity=0.40)]):
            response = self.client.post(URL, {"question": "weather in Harare"}, format="json")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["found"])
        self.assertIn("No matching documentation", response.json()["answer"])

    def test_gemini_rate_limit_maps_to_503_with_retry_after(self):
        error = genai_errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        with mock.patch(RETRIEVE, side_effect=error):
            response = self.client.post(URL, {"question": "filter"}, format="json")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response["Retry-After"], "60")

    def test_other_gemini_errors_map_to_502(self):
        error = genai_errors.ServerError(500, {"error": {"message": "boom", "status": "INTERNAL"}})
        with mock.patch(RETRIEVE, side_effect=error):
            response = self.client.post(URL, {"question": "filter"}, format="json")

        self.assertEqual(response.status_code, 502)

    def test_database_errors_map_to_503(self):
        with mock.patch(RETRIEVE, side_effect=OperationalError("down")):
            response = self.client.post(URL, {"question": "filter"}, format="json")

        self.assertEqual(response.status_code, 503)


def _fake_embeddings(texts, *args, **kwargs):
    """Unit vectors with one direction for "filter", one for "settings" and one for neither."""
    vectors = []
    for text in texts:
        topics = [float(word in text.lower()) for word in ("filter", "settings")]
        topics.append(float(not any(topics)))
        length = sum(topics) ** 0.5
        vectors.append([t / length for t in topics] + [0.0] * 1533)
    return vectors


class IndexAndRetrieveTests(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.content = Path(folder.name)
        (self.content / "guides").mkdir()
        (self.content / "_nav.yaml").write_text(
            "sections:\n  - id: guides\n    pages:\n      - id: filter\n      - id: mail\n", encoding="utf-8"
        )
        self.write("filter", "Filter", "Keep rows.\n\n## Settings\n\nChoose a column.")
        self.write("mail", "Mail", "Send customers.csv to your team.")

        self.embed = mock.Mock(side_effect=_fake_embeddings)
        for module in ("ingest", "retrieve"):
            patcher = mock.patch(f"node_editor.ai_assistant.RAG.{module}.embed_texts", self.embed)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, name, title, body):
        (self.content / "guides" / f"{name}.md").write_text(f"---\ntitle: {title}\n---\n{body}\n", encoding="utf-8")

    def index(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(content_dir=self.content)

    def test_indexes_new_files_then_skips_unchanged_ones(self):
        report = self.index()
        self.assertEqual((len(report["new"]), report["chunks"], report["embedded"]), (2, 3, 3))
        self.embed.reset_mock()
        self.assertEqual(len(self.index()["unchanged"]), 2)
        self.embed.assert_not_called()

    def test_an_edited_file_only_embeds_the_changed_section(self):
        self.index()
        document_id = RagDocument.objects.get(source_path="guides/filter.md").pk
        self.write("filter", "Filter", "Keep rows.\n\n## Settings\n\nChoose two columns.")
        report = self.index()
        self.assertEqual((report["reindexed"], report["chunks"], report["embedded"]), (["guides/filter.md"], 2, 1))
        chunks = RagChunk.objects.filter(document_id=document_id).order_by("chunk_index")
        self.assertEqual([c.content for c in chunks], ["Keep rows.", "Choose two columns."])

    def test_a_deleted_file_is_removed_with_its_chunks(self):
        self.index()
        (self.content / "guides" / "mail.md").unlink()
        self.assertEqual(self.index()["removed"], ["guides/mail.md"])
        self.assertFalse(RagChunk.objects.filter(heading="Mail").exists())

    def test_semantic_match_is_ranked_first_with_its_link(self):
        self.index()
        results = retrieve("filter settings", k=2, base_url="http://testserver")
        self.assertEqual([r.heading for r in results], ["Filter > Settings", "Filter"])
        self.assertEqual(results[0].url, "http://testserver/documentation/guides/filter/#settings")
        self.assertAlmostEqual(results[0].similarity, 1.0)

    def test_keyword_match_counts_when_meaning_does_not(self):
        self.index()
        # The fake embedding points at Filter; only the keyword search finds Mail.
        results = retrieve("filter customers.csv", k=3)
        mail = next(r for r in results if r.title == "Mail")
        self.assertAlmostEqual(mail.similarity, 0.0)
        self.assertGreater(mail.score, 1 / 61)

    def test_punctuation_and_operators_are_safe(self):
        self.index()
        for question in ("???", '-not "a & | ! b:*', "or or"):
            with self.subTest(question=question):
                self.assertEqual(len(retrieve(question)), 3)

    def test_langchain_retriever_returns_the_same_hits_as_documents(self):
        self.index()
        hits = retrieve("filter settings", k=2, base_url="http://testserver")
        documents = DocsRetriever(k=2, base_url="http://testserver", retries=1).invoke("filter settings")

        self.assertEqual([d.page_content for d in documents], [r.content for r in hits])
        self.assertEqual(documents[0].metadata["url"], "http://testserver/documentation/guides/filter/#settings")
        self.assertAlmostEqual(documents[0].metadata["similarity"], 1.0)
        self.assertNotIn("content", documents[0].metadata)
        self.assertEqual(self.embed.call_args.kwargs["retries"], 1)

    async def test_langchain_retriever_works_async(self):
        await sync_to_async(self.index)()
        documents = await DocsRetriever(k=1).ainvoke("filter settings")
        self.assertEqual([d.metadata["heading"] for d in documents], ["Filter > Settings"])


class ChunkerTests(SimpleTestCase):
    PAGE = (
        "---\ntitle: \"Filter\"\ndescription: \"Keep rows.\"\ndoc_type: \"node\"\ncategory: \"Data\"\n---\n"
        "# Filter\n\nIntro text.\n\n![shot](/static/x.webp)\n\n"
        "## Example workflow\n\n```python\n## not a heading\nprint(1)\n```\n\n"
        "## Settings\n\n| Setting | Key |\n| --- | --- |\n"
        + "".join(f"| Row {i} {'x' * 60} | `k{i}` |\n" for i in range(60))
    )

    def setUp(self):
        meta, body = split_front_matter(self.PAGE)
        self.chunks = chunk_document(meta, body)

    def test_headings_inside_code_fences_do_not_split(self):
        example = [c for c in self.chunks if c.heading == "Filter > Example workflow"]
        self.assertEqual(len(example), 1)
        self.assertIn("## not a heading", example[0].content)

    def test_long_tables_are_split_and_repeat_the_header(self):
        parts = [c for c in self.chunks if c.heading.startswith("Filter > Settings (")]
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertTrue(part.content.startswith("| Setting | Key |\n| --- | --- |"))
            self.assertLessEqual(len(part.content), 1800)

    def test_image_only_lines_are_dropped_and_context_is_embedded(self):
        intro = self.chunks[0]
        self.assertEqual(intro.heading, "Filter")
        self.assertNotIn("![shot]", intro.content)
        self.assertIn("Ruzivoflow node, category: Data", intro.embed_text)

    def test_anchor_matches_the_rendered_heading_id(self):
        settings = next(c for c in self.chunks if c.heading.startswith("Filter > Settings"))
        self.assertEqual(settings.anchor, "settings")
