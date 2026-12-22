"""Unit tests for Save Code readable compiler."""
import unittest

from node_editor.save_code.constants import CHART_TYPES, normalize_type
from node_editor.save_code.emitters import emit_plan, emit_step
from node_editor.save_code.form_utils import pick, truthy
from node_editor.save_code.generate import (
    build_generated_python,
    build_notebook,
    requirements_for_types,
)


ALL_TYPES = [
    "read_csv", "read_json", "read_excel", "save_file", "python_code", "get_api",
    "read_sql", "write_sql", "report", "send_mail",
    "filter", "cleaning", "aggregation", "bar_chart", "line_chart", "scatter_plot",
    "pie_chart", "heatmap", "time_series", "box_plot", "treemap", "flatten", "inspect",
    "schema_editor", "merge", "fuzzy_join", "rest_api", "save_code", "condition_router",
    "feature_select", "split_data", "preprocess", "train", "evaluation", "predict",
    "feature_rank", "clustering", "text_loader", "text_cleaner", "tokenizer",
    "text_embedding", "text_classification", "sentiment_analysis",
    "similarity_search", "ner", "save_document",
    "api", "join", "join_merge", "REST_API", "saveCode", "conditional", "if_else",
    "branch", "feature_selection", "Preprocess", "preprocessing", "evaluate",
    "feature_importance", "cluster",
]


class SaveCodeCompilerTests(unittest.TestCase):
    def test_emitters_cover_all_dispatcher_types(self):
        missing = []
        for t in ALL_TYPES:
            lines = emit_step({"id": f"n_{t}", "type": t, "name": t}, params={}, incoming=["u"])
            joined = "\n".join(lines)
            if "Unsupported node type" in joined and t not in ("save_code", "saveCode"):
                missing.append(t)
        self.assertEqual(missing, [])

    def test_read_json_export_is_plain_readable(self):
        ir = {
            "workflow_id": 24,
            "workflow_name": "zzz",
            "graph": {
                "nodes": [{
                    "id": "read_json1",
                    "type": "read_json",
                    "name": "Read JSON",
                    "node_id": 1,
                    "node_type": "sourceAnchor",
                    "position": {"x": 0, "y": 0},
                }],
                "edges": [],
            },
            "order": ["read_json1"],
            "parameters": {
                "read_json1": {"filepath": "fuzzy_join_test_01_teams_primary.json", "file_id": 562},
            },
            "incoming": {},
        }
        code = build_generated_python(ir, emit_plan(ir))
        # numpy is only pulled in for node types whose embedded helpers use
        # it (filter/cleaning/schema_editor/condition_router) — a lone
        # read_json node has no use for it, so it must not appear.
        self.assertNotIn("import numpy as np", code)
        self.assertIn("import pandas as pd", code)
        self.assertIn("import json", code)
        # Each node gets its own uniquely-named dataframe variable (derived
        # from its display name) instead of a single shared "df" — this is
        # what lets merge/fuzzy_join reference a real, defined variable for
        # each upstream branch instead of an undefined synthesized name.
        self.assertIn('read_json_filepath = "fuzzy_join_test_01_teams_primary.json"', code)
        # read_json.py builds the DataFrame from json.load(...), not
        # pd.read_json() (which auto-converts date-like/numeric-looking
        # strings and can silently diverge from the real node's output).
        self.assertIn("read_json_json_data = json.load(read_json_f)", code)
        self.assertIn("read_json_df = pd.DataFrame(read_json_json_data)", code)
        self.assertIn("print(read_json_df.head())", code)
        self.assertNotIn("GRAPH_NODES", code)
        self.assertNotIn("PARAMETERS", code)
        self.assertNotIn("rf_read_json", code)
        self.assertNotIn("standalone runtime", code.lower())
        self.assertLess(len(code), 900)

        nb = build_notebook(ir, emit_plan(ir))
        # A single node_item's cell carries its own imports (nothing useful
        # lives in an imports-only cell before any real code runs) and ends
        # with a bare `.head()` (not print(...), so Jupyter renders it as a
        # rich table) — no separate imports cell, no separate print cell.
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 1)
        cell_src = "".join(code_cells[0]["source"])
        self.assertIn("import json", cell_src)
        self.assertNotIn("import numpy as np", cell_src)
        self.assertIn("read_json_df = pd.DataFrame(read_json_json_data)", cell_src)
        self.assertIn("read_json_df.head()", cell_src)
        self.assertNotIn("print(", cell_src)

    def test_text_loader_export_embeds_the_real_extractors(self):
        ir = {
            "workflow_id": 31,
            "workflow_name": "contract review",
            "graph": {
                "nodes": [{
                    "id": "text_loader1",
                    "type": "text_loader",
                    "name": "Text Loader",
                    "node_id": 1,
                    "node_type": "sourceAnchor",
                    "position": {"x": 0, "y": 0},
                }],
                "edges": [],
            },
            "order": ["text_loader1"],
            "parameters": {
                "text_loader1": {
                    "filepath": "supply_agreement.pdf",
                    "file_id": 771,
                    "split_mode": "page",
                    "preview_max_rows": 5,
                },
            },
            "incoming": {},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn('text_loader_filepath = "supply_agreement.pdf"', code)
        self.assertIn("load_text_document(text_loader_filepath", code)
        # The extractors are embedded verbatim rather than paraphrased, so the
        # export reads the same bytes the live node does.
        self.assertIn("def extract_pdf(", code)
        self.assertIn("def extract_docx(", code)
        self.assertIn("def build_dataframe(", code)
        self.assertIn("import io", code)
        self.assertIn("import os", code)
        # file_id and the panel's preview row count mean nothing offline.
        self.assertNotIn("771", code)
        self.assertNotIn("preview_max_rows", code)
        self.assertIn("'split_mode': 'page'", code)

    def test_text_cleaner_export_embeds_the_real_cleaner(self):
        ir = {
            "workflow_id": 32,
            "workflow_name": "reviews",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "clean1", "type": "text_cleaner", "name": "Text Cleaner",
                        "node_id": 2, "node_type": "sourceTargetAnchor",
                        "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "clean1"}],
            },
            "order": ["load1", "clean1"],
            "parameters": {
                "load1": {"filepath": "reviews.txt", "split_mode": "paragraph"},
                "clean1": {
                    "operations": {"lowercase": True, "remove_urls": True},
                    "output_mode": "replace",
                    "node_item_id": 9,
                },
            },
            "incoming": {"clean1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        # The cleaner is embedded whole rather than paraphrased as pandas .str
        # calls, which is what keeps the export's operation ORDER identical to
        # the live node's — the one thing about this node that is invisible in
        # its output and impossible to check by eye.
        self.assertIn("def apply_text_cleaner(", code)
        self.assertIn("EXECUTION_ORDER = (", code)
        self.assertIn("def remove_stopwords(", code)
        self.assertIn("STOPWORDS_EN = frozenset(", code)
        self.assertIn("apply_text_cleaner(text_loader_df, text_cleaner_config)", code)
        # stdlib only — the built-in stopword list is what avoids an NLP dep.
        self.assertIn("import html", code)
        self.assertIn("import unicodedata", code)
        self.assertNotIn("import spacy", code)
        self.assertNotIn("import nltk", code)
        # Editor-only keys must not survive into an offline script.
        self.assertNotIn("node_item_id", code)

    def test_tokenizer_export_embeds_the_real_bpe(self):
        ir = {
            "workflow_id": 33,
            "workflow_name": "tokens",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "tok1", "type": "tokenizer", "name": "Tokenizer",
                        "node_id": 2, "node_type": "sourceTargetAnchor",
                        "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "tok1"}],
            },
            "order": ["load1", "tok1"],
            "parameters": {
                "load1": {"filepath": "reviews.txt", "split_mode": "paragraph"},
                "tok1": {
                    "mode": "subword", "num_merges": 40, "output_mode": "column",
                    "node_item_id": 9,
                },
            },
            "incoming": {"tok1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        # The merge table is learned from the data, so an export that
        # re-implemented BPE with different tie-breaking would segment the same
        # corpus differently while looking perfectly reasonable.
        self.assertIn("def learn_bpe(", code)
        self.assertIn("def apply_bpe(", code)
        self.assertIn("def tokenize_sentences(", code)
        self.assertIn("def apply_tokenizer(", code)
        self.assertIn("apply_tokenizer(text_loader_df, tokenizer_config)", code)
        self.assertIn("import json", code)
        self.assertIn("from collections import Counter", code)
        # stdlib only — no NLP package, which is the point of training on the
        # user's own text rather than shipping a pretrained vocabulary.
        self.assertNotIn("import nltk", code)
        self.assertNotIn("transformers", code)
        self.assertNotIn("node_item_id", code)

    def test_text_embedding_export_embeds_both_providers(self):
        ir = {
            "workflow_id": 34,
            "workflow_name": "vectors",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "emb1", "type": "text_embedding", "name": "Text Embedding",
                        "node_id": 2, "node_type": "sourceTargetAnchor",
                        "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "emb1"}],
            },
            "order": ["load1", "emb1"],
            "parameters": {
                "load1": {"filepath": "reviews.txt", "split_mode": "paragraph"},
                "emb1": {
                    "provider": "spacy", "dimensions": 128,
                    "spacy_model": "en_core_web_md", "pooling": "content",
                    "output_mode": "vector",
                    "execute_embedding": True, "node_item_id": 9,
                },
            },
            "incoming": {"emb1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn("def apply_text_embedding(", code)
        self.assertIn("def embed_with_spacy(", code)
        self.assertIn("def embed_with_tfidf(", code)
        self.assertIn("apply_text_embedding(text_loader_df, text_embedding_config)", code)
        self.assertIn("'provider': 'spacy'", code)
        # Both settings have to survive into the export, or it would silently
        # embed with different pooling than the node it came from and produce
        # vectors that look fine and are not comparable with the live ones.
        self.assertIn("'spacy_model': 'en_core_web_md'", code)
        self.assertIn("'pooling': 'content'", code)
        # Standalone: both providers run locally, so no API client and no key
        # handling has any business being in this export.
        self.assertNotIn("genai", code)
        self.assertNotIn("GEMINI_API_KEY", code)
        # The one thing an exported script can still be missing is the model
        # package, so the message naming it and the install command travels
        # with the code rather than being left to a stack trace.
        self.assertIn("python -m spacy download", code)
        self.assertNotIn("node_item_id", code)
        # execute_embedding is an editor-side guard against embedding on every
        # panel save; a script that was run deliberately has no use for it.
        self.assertNotIn("execute_embedding", code)

    def test_text_classification_export_embeds_both_methods(self):
        labels = [
            {"name": "Payment", "keywords": ["payment", "card"]},
            {"name": "Account", "keywords": ["log in", "password"]},
        ]
        ir = {
            "workflow_id": 35,
            "workflow_name": "triage",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "cls1", "type": "text_classification",
                        "name": "Text Classification", "node_id": 2,
                        "node_type": "sourceTargetAnchor", "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "cls1"}],
            },
            "order": ["load1", "cls1"],
            "parameters": {
                "load1": {"filepath": "messages.txt", "split_mode": "paragraph"},
                "cls1": {
                    "method": "keywords", "classification_type": "multiclass",
                    "labels": labels, "node_item_id": 9,
                },
            },
            "incoming": {"cls1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn("def build_keyword_matcher(", code)
        self.assertIn("def build_example_classifier(", code)
        self.assertIn("def apply_text_classification(", code)
        self.assertIn(
            "apply_text_classification(text_loader_df, text_classification_config)", code,
        )
        # The labels travel with the script — an export that lost them would
        # run and classify everything as "unclassified".
        self.assertIn("'Payment'", code)
        self.assertIn("'log in'", code)
        self.assertIn("import json", code)
        self.assertIn("from collections import Counter", code)
        # Standalone: no language-model client anywhere in this node's export.
        self.assertNotIn("genai", code)
        self.assertNotIn("node_item_id", code)

    def test_sentiment_analysis_export_embeds_the_lexicon_and_the_rules(self):
        ir = {
            "workflow_id": 36,
            "workflow_name": "mood",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "s1", "type": "sentiment_analysis",
                        "name": "Sentiment Analysis", "node_id": 2,
                        "node_type": "sourceTargetAnchor", "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "s1"}],
            },
            "order": ["load1", "s1"],
            "parameters": {
                "load1": {"filepath": "reviews.txt", "split_mode": "paragraph"},
                "s1": {
                    "scale": "three", "extra_lexicon": {"sick": 0.8}, "node_item_id": 9,
                },
            },
            "incoming": {"s1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn("def apply_sentiment_analysis(", code)
        self.assertIn("def score_document(", code)
        self.assertIn("def _is_negated(", code)
        self.assertIn("SENTIMENT_LEXICON", code)
        self.assertIn(
            "apply_sentiment_analysis(text_loader_df, sentiment_analysis_config)", code,
        )
        # The calibration constants have to travel verbatim: the same text only
        # gets the same label if the squash, the negation scale and the
        # contrast weights are the same numbers.
        self.assertIn("_SQUASH_ALPHA", code)
        self.assertIn("_NEGATION_SCALE", code)
        self.assertIn("_PRE_CONTRAST", code)
        self.assertIn("import math", code)
        # The user's own vocabulary is configuration, not code, and must survive.
        self.assertIn("'sick': 0.8", code)
        # Standalone: no language-model client in this node's export.
        self.assertNotIn("genai", code)
        self.assertNotIn("node_item_id", code)

    def test_similarity_search_export_carries_the_embedding_it_scores_against(self):
        ir = {
            "workflow_id": 37,
            "workflow_name": "search",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "q1", "type": "similarity_search",
                        "name": "Similarity Search", "node_id": 2,
                        "node_type": "sourceTargetAnchor", "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "q1"}],
            },
            "order": ["load1", "q1"],
            "parameters": {
                "load1": {"filepath": "faq.txt", "split_mode": "paragraph"},
                "q1": {
                    "query": "How can I reset my password?", "metric": "cosine",
                    "top_k": 3, "node_item_id": 9,
                },
            },
            "incoming": {"q1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn("def apply_similarity_search(", code)
        self.assertIn("def score_against(", code)
        # Text Embedding's own spaCy path travels with it. An export that
        # embedded the query with a second copy of that logic would be one
        # refactor away from scoring against a space the corpus is not in.
        self.assertIn("def embed_with_spacy(", code)
        self.assertIn("def l2_normalize(", code)
        self.assertIn(
            "apply_similarity_search(text_loader_df, similarity_search_config)", code,
        )
        self.assertIn("'query': 'How can I reset my password?'", code)
        self.assertIn("import json", code)
        self.assertNotIn("genai", code)
        self.assertNotIn("node_item_id", code)

    def test_ner_export_carries_the_recogniser_and_the_custom_phrases(self):
        ir = {
            "workflow_id": 51,
            "workflow_name": "entities",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "e1", "type": "ner", "name": "Entity Recognition",
                        "node_id": 2, "node_type": "sourceTargetAnchor",
                        "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "e1"}],
            },
            "order": ["load1", "e1"],
            "parameters": {
                "load1": {"filepath": "news.txt", "split_mode": "paragraph"},
                "e1": {
                    "output_mode": "entities", "node_item_id": 9,
                    "extra_entities": [
                        {"text": "Econet Wireless", "type": "ORGANIZATION"},
                    ],
                },
            },
            "incoming": {"e1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn("def apply_ner(", code)
        self.assertIn("def entities_in(", code)
        self.assertIn("def annotate(", code)
        # The three output shapes all travel, not just the configured one —
        # the export is a script someone edits, and changing output_mode in it
        # should not need the other two functions pasted back in.
        self.assertIn("def _entity_rows(", code)
        self.assertIn("def _entity_columns(", code)
        self.assertIn("def _annotated_column(", code)
        # The custom phrases are the correction, so losing them in the export
        # would silently change the answer.
        self.assertIn("'Econet Wireless'", code)
        self.assertIn("apply_ner(text_loader_df, entity_recognition_config)", code)
        self.assertIn("from collections import Counter", code)
        self.assertNotIn("genai", code)
        self.assertNotIn("node_item_id", code)

    def test_save_document_export_writes_a_real_file(self):
        ir = {
            "workflow_id": 61,
            "workflow_name": "handbook",
            "graph": {
                "nodes": [
                    {
                        "id": "load1", "type": "text_loader", "name": "Text Loader",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "s1", "type": "save_document", "name": "Save Document",
                        "node_id": 2, "node_type": "targetAnchor",
                        "position": {"x": 1, "y": 0},
                    },
                ],
                "edges": [{"source": "load1", "target": "s1"}],
            },
            "order": ["load1", "s1"],
            "parameters": {
                "load1": {"filepath": "handbook.txt", "split_mode": "paragraph"},
                "s1": {
                    "format": "pdf", "file_name": "handbook.docx",
                    "title": "Service Handbook", "heading_column": "source",
                    "node_item_id": 9,
                },
            },
            "incoming": {"s1": ["load1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn("def build_document(", code)
        self.assertIn("def document_blocks(", code)
        # All three renderers travel, not just the configured one: changing
        # "format" in the emitted config is the obvious edit to make.
        self.assertIn("def render_txt(", code)
        self.assertIn("def render_pdf(", code)
        self.assertIn("def render_docx(", code)
        self.assertIn("build_document(save_document_df, save_document_config)", code)
        # The typed .docx is replaced by the chosen format, not appended to.
        self.assertIn('save_document_path = "handbook" + ', code)
        self.assertNotIn("handbook.docx", code)
        self.assertIn("import io", code)
        self.assertNotIn("node_item_id", code)

    def test_save_document_requirements_cover_both_renderers(self):
        requirements = requirements_for_types(["save_document"])

        # Both, for the same reason report lists them: which one the export
        # needs depends on how the node was configured, and the type list alone
        # does not carry it.
        self.assertIn("reportlab>=4.0.0", requirements)
        self.assertIn("python-docx>=1.1.0", requirements)

    def test_ner_requirements_name_the_pipeline_it_needs(self):
        requirements = requirements_for_types(["ner"])

        # The entity recogniser is the model, so the model is the dependency —
        # unlike Text Classification, whose keyword method needs only a blank
        # tokenizer.
        self.assertIn("spacy>=3.7.0", requirements)
        self.assertTrue([r for r in requirements if "en_core_web_md" in r])
        self.assertFalse([r for r in requirements if "genai" in r])

    def test_similarity_search_requirements_name_the_pipeline_it_needs(self):
        requirements = requirements_for_types(["similarity_search"])

        self.assertIn("spacy>=3.7.0", requirements)
        self.assertTrue([r for r in requirements if "en_core_web_md" in r])

    def test_sentiment_analysis_requirements_name_the_pipeline_it_needs(self):
        requirements = requirements_for_types(["sentiment_analysis"])

        self.assertIn("spacy>=3.7.0", requirements)
        # Unlike Text Classification, this one needs a real pipeline: the
        # lemmatizer and parser are what attach negation and intensifiers.
        self.assertTrue([r for r in requirements if "en_core_web_md" in r])
        self.assertFalse([r for r in requirements if "genai" in r])

    def test_text_classification_requirements_cover_both_methods(self):
        requirements = requirements_for_types(["text_classification"])

        self.assertIn("spacy>=3.7.0", requirements)
        self.assertIn("scikit-learn>=1.3.0", requirements)
        # No model download: the keyword matcher uses spaCy's blank tokenizer.
        self.assertFalse([r for r in requirements if "en_core_web" in r])

    def test_text_embedding_requirements_cover_both_providers(self):
        requirements = requirements_for_types(["text_embedding"])

        self.assertIn("scikit-learn>=1.3.0", requirements)
        self.assertIn("spacy>=3.7.0", requirements)
        # Both providers are local, so an export needs no API client.
        self.assertFalse([r for r in requirements if "genai" in r])

    def test_tokenizer_needs_no_extra_requirements(self):
        self.assertEqual(
            requirements_for_types(["tokenizer"]),
            requirements_for_types([]),
        )

    def test_text_cleaner_needs_no_extra_requirements(self):
        """Everything it uses is stdlib or pandas, which is the point of the
        built-in stopword list."""
        self.assertEqual(
            requirements_for_types(["text_cleaner"]),
            requirements_for_types([]),
        )

    def test_text_loader_requirements_cover_both_document_formats(self):
        requirements = requirements_for_types(["text_loader"])

        self.assertIn("pypdf>=6.0.0", requirements)
        self.assertIn("python-docx>=1.1.0", requirements)

    def test_generated_python_linear_chain(self):
        ir = {
            "workflow_id": 1,
            "workflow_name": "demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}],
            },
            "order": ["a", "b"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"filter_column": "x", "filter_operator": "eq", "filter_value": 1},
            },
            "incoming": {"b": ["a"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        # Node "CSV" -> csv_df / csv_filepath; node "Filter" -> filter_df,
        # reading directly from csv_df (its actual upstream variable), not a
        # shared generic "df".
        self.assertIn("csv_df = pd.read_csv(csv_filepath)", code)
        # The mask and the .loc[] are written out, but the comparison
        # itself is filter.py's own (embedded verbatim): a hand-rolled
        # df["x"] == 1 would miss the real node's dtype-aware equals, which
        # is chosen from the column's dtype at runtime.
        self.assertIn("def _compare_values_for_equals(", code)
        self.assertIn('filter_mask = _compare_values_for_equals(csv_df["x"], 1)', code)
        self.assertIn("filter_df = csv_df.loc[filter_mask].copy()", code)
        # Reading the pipeline, aliasing the operator and ANDing the masks
        # are all settled at export time, so none of that travels.
        self.assertNotIn("def apply_filter_pipeline(", code)
        self.assertNotIn("def build_filter_mask(", code)
        self.assertNotIn("filter_filter_conditions", code)
        self.assertNotIn("rf_filter", code)

    def test_py_export_hoists_and_dedupes_chart_imports(self):
        ir = {
            "workflow_id": 2,
            "workflow_name": "charts",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "bar_chart", "name": "Bar 1", "node_id": 2, "node_type": "viz", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "pie_chart", "name": "Pie 1", "node_id": 3, "node_type": "viz", "position": {"x": 1, "y": 1}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "a", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"x_column": "x", "y_column": "y"},
                "c": {"labels_column": "x", "values_column": "y"},
            },
            "incoming": {"b": ["a"], "c": ["a"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        # Hoisted once at the top for the flat script...
        self.assertEqual(code.count("import plotly.express as px"), 1)
        # ...not once per chart node in the body.
        self.assertNotIn("# Bar 1\nimport plotly.express as px", code)

    def test_notebook_has_one_cell_per_node_plus_helpers(self):
        ir = {
            "workflow_id": 3,
            "workflow_name": "chart-notebook",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "bar_chart", "name": "Bar 1", "node_id": 3, "node_type": "viz", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"filter_column": "x", "filter_operator": "eq", "filter_value": 1},
                "c": {"x_column": "x", "y_column": "y"},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        nb = build_notebook(ir, emit_plan(ir))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        # One cell per node_item: CSV, Filter, Bar 1 (with the final
        # `.head()` preview appended, since it's last) — no separate
        # imports-only, helpers-only, or print-only cells.
        self.assertEqual(len(code_cells), 3)
        # Setup lands on the node that needs it, not all on cell 1: the CSV
        # cell gets pandas and nothing else, the filter helper block sits
        # with the filter call, and plotly is imported in the chart's cell.
        csv_cell_src = "".join(code_cells[0]["source"])
        self.assertIn("import pandas as pd", csv_cell_src)
        self.assertIn("csv_df = pd.read_csv(csv_filepath)", csv_cell_src)
        self.assertNotIn("import plotly", csv_cell_src)
        self.assertNotIn("def _compare_values_for_equals(", csv_cell_src)
        filter_cell_src = "".join(code_cells[1]["source"])
        self.assertIn("def _compare_values_for_equals(", filter_cell_src)
        self.assertIn('_compare_values_for_equals(csv_df["x"], 1)', filter_cell_src)
        self.assertNotIn("import plotly", filter_cell_src)
        bar_cell_src = "".join(code_cells[2]["source"])
        self.assertIn("import plotly.express as px", bar_cell_src)
        self.assertIn("px.bar(", bar_cell_src)
        # Chart last: the figure is the output, so no trailing preview.
        self.assertTrue(bar_cell_src.rstrip().endswith("bar_1_fig.show()"))
        self.assertNotIn(".head()", bar_cell_src)
        self.assertNotIn("print(", bar_cell_src)

    def test_chart_final_export_ends_on_the_figure(self):
        # A chart node doesn't transform anything — its out_var is the input
        # frame passed straight through — so a trailing {var}.head() re-printed
        # the PREVIOUS node's dataframe after the figure, as if the chart were
        # an intermediate step rather than the output.
        chart_params = {
            "bar_chart": {"x_column": "a", "y_column": "b"},
            "line_chart": {"x_column": "a", "y_column": "b"},
            "scatter_plot": {"x_column": "a", "y_column": "b"},
            "pie_chart": {"labels_column": "a", "values_column": "b"},
            "time_series": {"x_column": "a", "y_column": "b"},
            "box_plot": {"x_column": "a", "y_column": "b"},
            "heatmap": {"x_column": "a", "y_column": "b", "z_column": "c"},
            "treemap": {"labels_column": "a", "parents_column": "b"},
        }
        self.assertEqual(set(chart_params), set(CHART_TYPES))
        for ntype, params in chart_params.items():
            with self.subTest(ntype):
                ir = self._single_node_ir(ntype, "Chart", params)
                plan = emit_plan(ir)
                code = build_generated_python(ir, plan)
                self.assertTrue(code.rstrip().endswith("chart_fig.show()"), code[-200:])
                self.assertNotIn(".head()", code)
                cells = [c for c in build_notebook(ir, plan)["cells"] if c["cell_type"] == "code"]
                last = "".join(cells[-1]["source"]).rstrip()
                self.assertTrue(last.endswith("chart_fig.show()"), last[-200:])

    def test_charts_keep_their_template_background_for_notebooks(self):
        # Reported live: exported charts had near-invisible axis labels in
        # Jupyter. The live node forces paper/plot_bgcolor transparent so the
        # figure blends into the editor canvas, which paints its own dark
        # background. A notebook has no canvas, so the page shows through and
        # plotly_dark's #f2f5fa font lands on white — 1.09:1 contrast.
        # Leaving each template's own background in place gives the figure
        # its own contrast in either notebook theme.
        for theme in ("plotly_dark", "plotly_white", "simple_white", "none"):
            with self.subTest(theme):
                ir = self._single_node_ir("bar_chart", "Chart", {
                    "x_column": "region", "y_column": "signups", "theme": theme,
                })
                code = build_generated_python(ir, emit_plan(ir))
                self.assertNotIn("paper_bgcolor", code)
                self.assertNotIn("plot_bgcolor", code)
                self.assertNotIn("rgba(0,0,0,0)", code)
                self.assertIn("autosize=True", code)
                if theme == "none":
                    self.assertNotIn("template=", code)
                else:
                    self.assertIn(f'template="{theme}"', code)

    def test_non_chart_final_export_still_previews(self):
        # The preview is only dropped for a chart-final plan; everything else
        # still ends on its dataframe.
        ir = self._single_node_ir("filter", "Filter", {
            "filter_pipeline": [{"column": "region", "operator": "eq", "value": "EU"}],
        })
        plan = emit_plan(ir)
        self.assertTrue(build_generated_python(ir, plan).rstrip().endswith("print(filter_df.head())"))
        cells = [c for c in build_notebook(ir, plan)["cells"] if c["cell_type"] == "code"]
        self.assertTrue("".join(cells[-1]["source"]).rstrip().endswith("filter_df.head()"))

    def test_mid_plan_chart_does_not_suppress_the_final_preview(self):
        # Only the LAST step decides — a chart in the middle still leaves the
        # real final node's preview in place.
        ir = {
            "workflow_id": 44,
            "workflow_name": "chart-in-the-middle",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "bar_chart", "name": "Chart", "node_id": 2, "node_type": "viz", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "filter", "name": "Filter", "node_id": 3, "node_type": "data", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"x_column": "a", "y_column": "b"},
                "c": {"filter_pipeline": [{"column": "region", "operator": "eq", "value": "EU"}]},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("chart_fig.show()", code)
        self.assertTrue(code.rstrip().endswith("print(filter_df.head())"))

    def _merge_ir(self, merge_params):
        return {
            "workflow_id": 5,
            "workflow_name": "merge-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_json", "name": "Orders", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "read_json", "name": "Customers", "node_id": 2, "node_type": "data", "position": {"x": 0, "y": 100}},
                    {"id": "m", "type": "merge", "name": "Merge", "node_id": 3, "node_type": "data", "position": {"x": 1, "y": 50}},
                ],
                "edges": [{"source": "a", "target": "m"}, {"source": "b", "target": "m"}],
            },
            "order": ["a", "b", "m"],
            "parameters": {
                "a": {"filepath": "orders.json"},
                "b": {"filepath": "customers.json"},
                "m": {**merge_params, "_left_html_id": "a", "_right_html_id": "b"},
            },
            "incoming": {"m": ["a", "b"]},
        }

    def test_simple_merge_skips_embedded_helper(self):
        # Default config (suffix resolution, every column kept) is exactly
        # what a plain df.merge() call already does — dragging in the
        # ~150-line merge_pair helper (and the "typing" import it needs)
        # for a node that never calls anything but suffix-merge is dead
        # weight the export shouldn't carry.
        ir = self._merge_ir({
            "how": "inner",
            "suffixes": ["_x", "_y"],
            "join_keys": {"left": ["customer_name"], "right": ["customer_name"]},
            "conflict_resolution": "suffix",
            "keep_all_columns": True,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def merge_pair(", code)
        self.assertNotIn("from typing import", code)
        self.assertIn(
            "merge_df = orders_df.merge(customers_df, how=\"inner\", "
            "left_on=['customer_name'], right_on=['customer_name'], suffixes=('_x', '_y'))",
            code,
        )

    def test_complex_merge_still_uses_embedded_helper(self):
        # keep_all_columns=False (output-column filtering) has no plain
        # df.merge() equivalent — must still go through the real merge_pair.
        ir = self._merge_ir({
            "how": "inner",
            "join_keys": {"left": ["customer_name"], "right": ["customer_name"]},
            "conflict_resolution": "suffix",
            "keep_all_columns": False,
            "output_columns": ["customer_name", "amount"],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def merge_pair(", code)
        self.assertIn("from typing import", code)
        self.assertIn("merge_df = merge_pair(orders_df, customers_df,", code)

        # Same for manual conflict resolution — no plain-merge equivalent.
        ir2 = self._merge_ir({
            "how": "inner",
            "join_keys": {"left": ["customer_name"], "right": ["customer_name"]},
            "conflict_resolution": "manual",
            "manual_renames": {"amount": "customer_amount"},
        })
        code2 = build_generated_python(ir2, emit_plan(ir2))
        self.assertIn("def merge_pair(", code2)

    def test_filter_without_conditions_skips_embedded_helper(self):
        ir = {
            "workflow_id": 6,
            "workflow_name": "filter-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}],
            },
            "order": ["a", "b"],
            "parameters": {"a": {"filepath": "one.csv"}, "b": {}},
            "incoming": {"b": ["a"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def apply_filter_pipeline(", code)
        self.assertNotIn("import numpy as np", code)
        self.assertNotIn("import re", code)
        self.assertIn("filter_df = csv_df  # No filter conditions configured", code)

    def _collision_ir(self, second_type, second_params):
        """read_csv -> aggregation (full helper) -> a type that clashes with it."""
        return {
            "workflow_id": 42,
            "workflow_name": "collision-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "aggregation", "name": "Agg", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": second_type, "name": "Second", "node_id": 3, "node_type": "data", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                # An operation the node rejects forces the real aggregation
                # helper — everything it accepts is written out as pandas.
                "b": {
                    "group_by": ["region"],
                    "aggregation_rules": [{"column": "qty", "operation": "kurtosis", "output_column": "total"}],
                },
                "c": second_params,
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }

    def test_clashing_helper_names_are_qualified_per_type(self):
        # aggregation._normalize_op(raw: str) and schema_editor._normalize_op(op: dict)
        # are unrelated functions that happen to share a name in their own
        # modules. Concatenated into one script the later definition used to
        # win, so run_aggregation() called schema_editor's and crashed with
        # "dictionary update sequence element #0 has length 1".
        ir = self._collision_ir("schema_editor", {
            # An op the node doesn't know, so this node falls back too.
            "compiled": [{"op": "transmogrify", "columns": ["total"]}],
            "schema_version": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _aggregation_normalize_op(", code)
        self.assertIn("def _schema_editor_normalize_op(", code)
        self.assertNotIn("def _normalize_op(", code)
        # Each block calls its own, and the entry points keep their real names.
        self.assertIn("op = _aggregation_normalize_op(rule.get(\"operation\"))", code)
        self.assertIn("normalized = _schema_editor_normalize_op(op)", code)
        self.assertIn("def run_aggregation(", code)
        self.assertIn("def execute_schema_editor(", code)
        compile(code, "<generated>", "exec")

    def _filter_and_router_ir(self, filter_operator, *, router_aggregate="median"):
        return {
            "workflow_id": 43,
            "workflow_name": "operator-tables",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "condition_router", "name": "Route", "node_id": 3, "node_type": "misc", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"filter_pipeline": [{"column": "qty", "operator": filter_operator, "value": "3"}]},
                # "median" is not one of the node's aggregates, so this
                # router falls back and embeds its own helpers — which is what
                # puts two same-named definitions in one script.
                "c": {"column": "qty", "operator": "gt", "value": "4",
                      "aggregate": router_aggregate},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }

    ROUTER_HELPER_NAMES = (
        "resolve_column_value", "evaluate_condition", "normalize_router_operator",
        "_compare_booleans", "_apply_ordered_op", "_series_as_bool", "_try_parse_number",
    )

    def test_condition_router_is_written_as_plain_pandas(self):
        # The column, the aggregate, the operator and the compared value are
        # all form fields — and the aggregate settles the value's type, so a
        # numeric one leaves a single comparison behind.
        ir = self._single_node_ir("condition_router", "Route", {
            "column": "qty", "aggregate": "max", "operator": "gt", "value": "4",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('route_numeric = pd.to_numeric(route_df["qty"], errors="coerce")', code)
        self.assertIn("route_value = float(route_numeric.max())", code)
        self.assertIn("route_condition_met = route_value > 4.0", code)
        for name in self.ROUTER_HELPER_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("_OPERATOR_ALIASES", code)
        compile(code, "<generated>", "exec")

    def test_condition_router_first_keeps_the_whole_comparison_chain(self):
        # "first" is the one aggregate that doesn't settle the type, so the
        # bool / number / text chain has to survive.
        ir = self._single_node_ir("condition_router", "Route", {
            "column": "qty", "aggregate": "first", "operator": "gte", "value": 10,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("if isinstance(route_value, (bool, np.bool_)):", code)
        self.assertIn("route_condition_met = route_number >= 10.0", code)
        self.assertIn("route_condition_met = route_text >= \"10\"", code)
        for name in self.ROUTER_HELPER_NAMES:
            self.assertNotIn(f"def {name}(", code)
        compile(code, "<generated>", "exec")

    def test_condition_router_unsupported_aggregate_falls_back(self):
        ir = self._single_node_ir("condition_router", "Route", {
            "column": "qty", "aggregate": "median", "operator": "gt", "value": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def resolve_column_value(", code)
        self.assertIn("route_router_value, route_router_source = resolve_column_value(", code)

    def test_filter_and_router_keep_their_own_number_parser(self):
        # The quieter half of the same bug: filter and condition_router both
        # define _try_parse_number with DIFFERENT contents, so one silently
        # rebinding the other's produced wrong rows rather than an error. Both
        # nodes have to be on their fallback path for the two to meet.
        code = build_generated_python(
            self._filter_and_router_ir("gt"), emit_plan(self._filter_and_router_ir("gt"))
        )
        self.assertIn("def _filter_try_parse_number(", code)
        self.assertIn("def _condition_router_try_parse_number(", code)
        self.assertNotIn("\ndef _try_parse_number(", code)
        # The operator tables used to collide too. They no longer can on this
        # path: the filter's operator is resolved at export time, so its
        # tables aren't embedded at all — leaving the router the only owner,
        # which means its own keep their real names rather than being
        # qualified out of a collision that no longer happens.
        for name in ("_OPERATOR_ALIASES", "_SUPPORTED_OPS"):
            self.assertNotIn(f"_filter{name} = ", code)
            self.assertNotIn(f"_condition_router{name} = ", code)
            self.assertIn(f"\n{name} = ", code)
        compile(code, "<generated>", "exec")

    def test_fallback_filter_and_router_keep_their_own_operator_tables(self):
        # A filter that falls back does embed its own operator tables, and
        # they still must not rebind the router's — same names, different
        # contents.
        ir = self._filter_and_router_ir("is_prime")
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def apply_filter_pipeline(", code)
        for name in ("_OPERATOR_ALIASES", "_SUPPORTED_OPS"):
            self.assertIn(f"_filter{name} = ", code)
            self.assertIn(f"_condition_router{name} = ", code)
            self.assertNotIn(f"\n{name} = ", code)
        self.assertIn("def _filter_try_parse_number(", code)
        self.assertIn("def _condition_router_try_parse_number(", code)
        compile(code, "<generated>", "exec")

    FILTER_PLUMBING_NAMES = (
        "apply_filter_pipeline", "build_filter_mask", "normalize_filter_operator",
        "parse_filter_conditions",
    )

    def assertNoFilterPlumbing(self, code):
        for name in self.FILTER_PLUMBING_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("_OPERATOR_ALIASES", code)
        self.assertNotIn("filter_conditions = [", code)

    def test_filter_text_conditions_are_written_as_plain_pandas(self):
        # contains/starts_with/ends_with are one pandas call each and need
        # nothing from the column's dtype, so nothing has to travel with them.
        ir = self._single_node_ir("filter", "Filter", {
            "filter_pipeline": [
                {"column": "name", "operator": "contains", "value": "mr"},
                {"column": "ticket", "operator": "startswith", "value": "A"},
            ],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn(
            'filter_mask = csv_df["name"].astype("string").fillna("")'
            '.str.contains("mr", case=False, na=False, regex=True)',
            code,
        )
        self.assertIn(
            'filter_mask &= csv_df["ticket"].astype("string").fillna("")'
            '.str.lower().str.startswith("a", na=False)',
            code,
        )
        self.assertIn("filter_df = csv_df.loc[filter_mask].copy()", code)
        self.assertNoFilterPlumbing(code)
        self.assertNotIn("def _compare_values_for_equals(", code)
        self.assertNotIn("def _mask_numeric_compare(", code)
        # Nothing embedded means nothing needs numpy either.
        self.assertNotIn("import numpy as np", code)

    def test_filter_embeds_only_the_comparison_its_operators_need(self):
        # equals and the ordered comparisons each pick their comparison from
        # the column's dtype at runtime, so each keeps its own function — and
        # only its own.
        equals_ir = self._single_node_ir("filter", "Filter", {
            "filter_pipeline": [{"column": "region", "operator": "eq", "value": "EU"}],
        })
        equals_code = build_generated_python(equals_ir, emit_plan(equals_ir))
        self.assertIn("def _compare_values_for_equals(", equals_code)
        self.assertIn("def _numeric_equals_mask(", equals_code)
        self.assertNotIn("def _mask_numeric_compare(", equals_code)
        self.assertNotIn("def _apply_ordered_compare(", equals_code)
        self.assertNoFilterPlumbing(equals_code)

        ordered_ir = self._single_node_ir("filter", "Filter", {
            "filter_pipeline": [{"column": "qty", "operator": "gte", "value": "3"}],
        })
        ordered_code = build_generated_python(ordered_ir, emit_plan(ordered_ir))
        self.assertIn("def _mask_numeric_compare(", ordered_code)
        self.assertIn("def _apply_ordered_compare(", ordered_code)
        self.assertNotIn("def _compare_values_for_equals(", ordered_code)
        self.assertNotIn("def _numeric_equals_mask(", ordered_code)
        self.assertNoFilterPlumbing(ordered_code)

    def test_filter_equals_blank_needs_no_helper_at_all(self):
        # "is this column empty" is the one equals that needs no dtype
        # knowledge — it is the node's own first branch.
        ir = self._single_node_ir("filter", "Filter", {
            "filter_pipeline": [{"column": "cabin", "operator": "equals", "value": None}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('filter_mask = csv_df["cabin"].isna()', code)
        self.assertNotIn("def _compare_values_for_equals(", code)
        self.assertNoFilterPlumbing(code)

    def test_filter_unsupported_operator_falls_back_to_the_real_pipeline(self):
        # An operator the node rejects must raise the node's own error, not a
        # hand-rolled approximation of it.
        ir = self._single_node_ir("filter", "Filter", {
            "filter_pipeline": [{"column": "qty", "operator": "is_prime", "value": "3"}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def apply_filter_pipeline(", code)
        self.assertIn("def build_filter_mask(", code)
        self.assertIn("filter_df = apply_filter_pipeline(csv_df, filter_filter_conditions)", code)

    def test_filter_ordered_comparison_without_a_value_falls_back(self):
        # build_filter_mask names the column missing a value; that error is
        # worth more than an inlined comparison.
        ir = self._single_node_ir("filter", "Filter", {
            "filter_pipeline": [{"column": "qty", "operator": "gte", "value": ""}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def apply_filter_pipeline(", code)
        self.assertIn("filter_df = apply_filter_pipeline(csv_df, filter_filter_conditions)", code)

    def test_identical_shared_helper_is_defined_once(self):
        # _pick is byte-identical in aggregation and merge — a hand-written
        # script would define it once, so renaming both would just be noise.
        ir = self._collision_ir("merge", {"join_type": "cross"})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertEqual(code.count("def _pick("), 1)
        self.assertNotIn("def _aggregation_pick(", code)
        self.assertNotIn("def _merge_pick(", code)
        compile(code, "<generated>", "exec")

    def test_imports_are_narrowed_to_the_embedded_slice(self):
        # A schema_editor node that only casts uses neither `ast` nor `re`
        # (the "calculate" op's expression parser), so gating those on the
        # node type — or even on the helper key — imported modules the script
        # never touches.
        ir = self._single_node_ir("schema_editor", "Cast", {
            "compiled": [{"op": "cast", "strict": False,
                          "dtypes": [{"column": "x", "dtype": "string"}]}],
            "schema_version": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("import ast", code)
        self.assertNotIn("import re", code)
        # np survives: _coerce_bool checks np.integer.
        self.assertIn("import numpy as np", code)
        # typing narrows to the names the embedded slice actually annotates —
        # Callable/Dict/List/Tuple/Union appear nowhere in a cast-only block.
        self.assertIn("from typing import Any, Optional, Sequence\n", code)

        # The op that does need them proves the gate is on the slice, not the
        # node type: same node type, both modules imported.
        calc_ir = self._single_node_ir("schema_editor", "Calc", {
            "compiled": [{"op": "calculate", "expressions": [
                {"output_column": "y", "expression": "x * 2"}]}],
            "schema_version": 1,
        })
        calc_code = build_generated_python(calc_ir, emit_plan(calc_ir))
        self.assertIn("import ast", calc_code)
        self.assertIn("import re", calc_code)

    def test_schema_editor_pipeline_that_compiles_to_nothing_passes_through(self):
        # A schema_pipeline that compiles to no ops — empty, or steps the
        # compiler skips — is resolved at export time to "nothing to do".
        # The live node passes the frame through unchanged, and so must the
        # export, without embedding a module to do it.
        for label, params in (
            ("empty", {"schema_pipeline": [], "schema_version": 1}),
            ("no usable steps", {"schema_pipeline": [{"type": "not_a_real_step"}], "schema_version": 1}),
            ("every step disabled", {"schema_pipeline": [
                {"step": "drop", "enabled": False, "config": {"columns": ["x"]}}], "schema_version": 1}),
        ):
            with self.subTest(label):
                ir = self._single_node_ir("schema_editor", "Edit", params)
                code = build_generated_python(ir, emit_plan(ir))
                self.assertIn("edit_df = csv_df  # No schema edits configured", code)
                self.assertNotIn("def compile_schema_pipeline(", code)
                self.assertNotIn("def execute_schema_editor(", code)
                ns = {}
                exec(compile(code.replace('pd.read_csv(csv_filepath)', 'pd.DataFrame({"x": [1, 3]})'),
                             "<generated>", "exec"), ns)
                self.assertEqual(list(ns["edit_df"]["x"]), [1, 3])

    def test_schema_editor_unresolvable_config_falls_back_to_the_real_entry_point(self):
        # A config resolve_compiled_ops itself rejects can't be reduced here,
        # so the raw params go to the real execute_schema_editor — which needs
        # compile_schema_pipeline present to raise the node's own error rather
        # than NameError.
        ir = self._single_node_ir("schema_editor", "Edit", {
            "schema_pipeline": "not a list", "schema_version": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def compile_schema_pipeline(", code)
        self.assertIn("def _compile_ui_step(", code)
        self.assertIn("def execute_schema_editor(", code)
        self.assertIn("edit_df = execute_schema_editor(csv_df,", code)

    def test_schema_editor_rejects_an_unknown_version_the_way_the_node_does(self):
        ir = self._single_node_ir("schema_editor", "Edit", {
            "compiled": [{"op": "drop", "columns": ["x"]}], "schema_version": 99,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("class UnsupportedSchemaVersion(", code)
        self.assertIn("edit_df = execute_schema_editor(csv_df,", code)

    def test_schema_editor_resolved_ops_skip_the_ui_step_compiler(self):
        # The flip side: when ops DO resolve at export time they're baked in,
        # resolve_compiled_ops returns on the "compiled" branch, and the
        # ~100-line compiler stays out of the script.
        ir = self._single_node_ir("schema_editor", "Sort", {
            "compiled": [{"op": "sort", "strict": False, "by": ["x"], "ascending": [False]}],
            "schema_version": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def compile_schema_pipeline(", code)
        self.assertNotIn("def _compile_ui_step(", code)

    def test_notebook_puts_helper_block_in_its_own_node_cell(self):
        # The schema editor is the only caller of the cast machinery, so its
        # ~100 lines belong in ITS cell — not buried on top of the unrelated
        # read_csv that happens to come first.
        ir = self._single_node_ir("schema_editor", "Cast", {
            "compiled": [{"op": "cast", "strict": False,
                          "dtypes": [{"column": "x", "dtype": "string"}]}],
            "schema_version": 1,
        })
        cells = [c for c in build_notebook(ir, emit_plan(ir))["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 2)
        csv_src = "".join(cells[0]["source"])
        self.assertNotIn("def _cast_series(", csv_src)
        self.assertNotIn("import numpy as np", csv_src)
        self.assertLess(len(csv_src.splitlines()), 8)
        schema_src = "".join(cells[1]["source"])
        self.assertIn("import numpy as np", schema_src)
        self.assertIn("def _cast_series(", schema_src)
        self.assertIn("cast_df = _apply_cast(csv_df,", schema_src)

    def _single_node_ir(self, ntype, name, params, *, workflow_id=100):
        return {
            "workflow_id": workflow_id,
            "workflow_name": f"{ntype}-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": ntype, "name": name, "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}],
            },
            "order": ["a", "b"],
            "parameters": {"a": {"filepath": "one.csv"}, "b": params},
            "incoming": {"b": ["a"]},
        }

    CLEANING_HELPER_NAMES = (
        "_run_pipeline", "_step_is_enabled", "_coerce_bool",
        "_step_duplicates", "_step_missing_values", "_step_text_clean",
        "_step_column_names", "_step_outliers", "_step_value_mapping",
        "_step_validation", "_to_snake_case", "_iqr_mask", "_clean_text_series",
    )

    def assertNoCleaningHelpers(self, code):
        for name in self.CLEANING_HELPER_NAMES:
            self.assertNotIn(f"def {name}(", code)
        # ...nor the config those helpers exist to interpret.
        self.assertNotIn("cleaning_pipeline = [", code)

    def test_cleaning_steps_are_written_as_plain_pandas(self):
        # The pipeline config, the enabled flags and the dispatch order are
        # all settled at export time, so the script gets the pandas each
        # enabled step means and none of _run_pipeline's machinery
        # (cleaning.py's own bug report: "unnecessary helper functions").
        ir = self._single_node_ir("cleaning", "Cleaning", {
            "cleaning_pipeline": [
                {"step": "duplicates", "enabled": True, "config": {"mode": "all"}},
                {"step": "missing_values", "enabled": True, "config": {"strategy": "fill_mean"}},
                {"step": "text_clean", "enabled": False, "config": {"trim_whitespace": True}},
            ],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn(
            'cleaning_df = csv_df.drop_duplicates(keep="first").reset_index(drop=True)', code
        )
        self.assertIn("for cleaning_column in cleaning_df.columns:", code)
        self.assertIn(
            "cleaning_df[cleaning_column] = cleaning_df[cleaning_column]"
            ".fillna(cleaning_df[cleaning_column].mean())",
            code,
        )
        # The disabled step contributes nothing at all.
        self.assertNotIn("str.strip()", code)
        self.assertNoCleaningHelpers(code)

    def test_cleaning_with_no_enabled_steps_passes_through(self):
        # A saved pipeline with every step switched off is not the same as no
        # pipeline: it must still not reach for a dispatcher that isn't there.
        ir = self._single_node_ir("cleaning", "Cleaning", {
            "cleaning_pipeline": [
                {"step": "duplicates", "enabled": False, "config": {"mode": "all"}},
                {"step": "validation", "enabled": False, "config": {"rules": []}},
            ],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("cleaning_df = csv_df  # No cleaning steps enabled", code)
        self.assertNoCleaningHelpers(code)

    def test_cleaning_unsupported_config_falls_back_to_the_real_pipeline(self):
        # A strategy the emitter can't reduce is handed to the real
        # _run_pipeline with the raw config, so the export raises the node's
        # own error instead of a hand-rolled approximation of it — and still
        # embeds only the one step that config names.
        ir = self._single_node_ir("cleaning", "Cleaning", {
            "cleaning_pipeline": [
                {"step": "missing_values", "enabled": True, "config": {"strategy": "fill_bayes"}},
            ],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _run_pipeline(", code)
        self.assertIn("def _step_missing_values(", code)
        self.assertIn("cleaning_df, cleaning_cleaning_extra = _run_pipeline(csv_df,", code)
        for unused in (
            "_step_duplicates", "_step_text_clean", "_step_outliers",
            "_step_value_mapping", "_step_validation", "_step_column_names",
        ):
            self.assertNotIn(f"def {unused}(", code)

    def test_cleaning_two_fallback_nodes_union_selectors(self):
        # Two cleaning nodes that both fall back, on different steps, share
        # one embedded block covering the union of the two — not the full
        # 7-step machinery.
        ir = {
            "workflow_id": 101,
            "workflow_name": "cleaning-union",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "cleaning", "name": "Dedup", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "cleaning", "name": "Validate", "node_id": 3, "node_type": "data", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                # "by column" with no columns, and an unknown rule: both are
                # errors the node raises and the emitter declines to reduce.
                "b": {"cleaning_pipeline": [
                    {"step": "duplicates", "enabled": True, "config": {"mode": "subset"}},
                ]},
                "c": {"cleaning_pipeline": [
                    {"step": "validation", "enabled": True, "config": {
                        "rules": [{"column": "x", "rule_type": "is_prime"}],
                    }},
                ]},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _step_duplicates(", code)
        self.assertIn("def _step_validation(", code)
        self.assertNotIn("def _step_text_clean(", code)
        self.assertNotIn("def _step_outliers(", code)
        # Only one _run_pipeline definition — the block is shared, not duplicated.
        self.assertEqual(code.count("def _run_pipeline("), 1)

    SCHEMA_DISPATCH_NAMES = (
        "execute_schema_editor", "apply_schema_op", "resolve_compiled_ops",
        "compile_schema_pipeline", "_normalize_op", "_order_ops",
    )

    def assertNoSchemaDispatch(self, code):
        for name in self.SCHEMA_DISPATCH_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("_OP_HANDLERS", code)
        self.assertNotIn("EXECUTION_ORDER", code)

    def test_schema_editor_ops_are_written_as_plain_pandas(self):
        # Resolving the pipeline, ordering the ops and canonicalizing their
        # alias fields are all settled at export time, so the script gets the
        # pandas each op means and none of the dispatch. Note the ops come
        # out in EXECUTION_ORDER, not the order they were configured in.
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [
                {"op": "sort", "by": ["age"], "ascending": [False]},
                {"op": "drop", "columns": ["cabin"]},
            ],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('schema_df = csv_df.drop(columns=["cabin"], errors="ignore")', code)
        self.assertIn(
            'schema_df = schema_df.sort_values(by=["age"], ascending=[False], '
            'kind="mergesort").reset_index(drop=True)',
            code,
        )
        self.assertLess(code.index("drop(columns="), code.index("sort_values("))
        self.assertNoSchemaDispatch(code)
        self.assertNotIn("def _apply_drop(", code)
        self.assertNotIn("def _apply_sort(", code)

    def test_schema_editor_keep_mode_exports_the_kept_columns(self):
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [{"op": "drop", "mode": "keep", "columns": ["c", "a"], "strict": True}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        ns = {}
        exec(compile(code.replace(
            'pd.read_csv(csv_filepath)', 'pd.DataFrame({"a": [1], "b": [2], "c": [3]})',
        ), "<generated>", "exec"), ns)
        self.assertEqual(list(ns["schema_df"].columns), ["a", "c"])

    def test_schema_editor_added_rows_are_exported_with_their_conversion(self):
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [{"op": "add_rows", "rows": [{"a": "2"}], "strict": True}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        ns = {}
        exec(compile(code.replace(
            'pd.read_csv(csv_filepath)', 'pd.DataFrame({"a": [1], "b": ["x"]})',
        ), "<generated>", "exec"), ns)
        self.assertEqual(ns["schema_df"]["a"].tolist(), [1, 2])
        self.assertEqual(len(ns["schema_df"]), 2)

    def test_schema_editor_guards_the_edits_pandas_would_do_silently(self):
        # df.rename() onto an existing name yields two columns of that name,
        # and duplicate-onto-an-existing-column replaces it. The node refuses
        # both; losing that would be silent data loss, not a nicer message.
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [{"op": "rename", "mapping": {"old": "new"}}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('schema_existing = [c for c in ["new"] if c in csv_df.columns]', code)
        self.assertIn('schema_df = csv_df.rename(columns={"old": "new"})', code)
        self.assertNoSchemaDispatch(code)

    def test_schema_editor_rename_only_skips_cast_and_calculate(self):
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [{"op": "rename", "mapping": {"old": "new"}}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def _apply_rename(", code)
        # Their *definitions* must be omitted. resolve_compiled_ops's own
        # body still textually references compile_schema_pipeline in its
        # dead fallback branch (never reached, since "compiled" is always
        # baked in non-empty) — that's expected, not a leftover dependency.
        self.assertNotIn("def _apply_cast(", code)
        self.assertNotIn("def _apply_calculate(", code)
        self.assertNotIn("def _compile_ui_step(", code)
        self.assertNotIn("def compile_schema_pipeline(", code)
        self.assertNotIn("UI_DTYPE_ALIASES =", code)

    def test_schema_editor_cast_pulls_in_ui_dtype_aliases(self):
        # Regression: _map_ui_dtype (called from both _normalize_op's cast
        # branch and _apply_cast itself) depends on UI_DTYPE_ALIASES — both
        # must travel together whenever "cast" is active, or this is a
        # NameError waiting to happen the moment cast actually runs.
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [{"op": "cast", "dtypes": [{"column": "amount", "dtype": "int64"}]}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _apply_cast(", code)
        self.assertIn("UI_DTYPE_ALIASES", code)
        self.assertIn("def _map_ui_dtype(", code)
        self.assertNotIn("def _apply_rename(", code)

    AGGREGATION_DISPATCH_NAMES = (
        "run_aggregation", "_run_groupby_agg", "_build_named_aggs", "_post_process",
        "_is_pivot_mode", "_apply_custom_expressions", "_eval_custom_expression",
    )

    def assertNoAggregationDispatch(self, code):
        for name in self.AGGREGATION_DISPATCH_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("aggregation_params = {", code)

    def test_simple_aggregation_skips_embedded_helper(self):
        ir = self._single_node_ir("aggregation", "Agg", {
            "group_by": ["grp"],
            "aggregation_rules": [{"column": "val", "operation": "avg", "output_column": "val_avg"}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn(
            'agg_df = (csv_df.groupby(["grp"], dropna=False)\n'
            '    .agg(**{\n'
            '        "val_avg": pd.NamedAgg(column="val", aggfunc="mean"),\n'
            '    })\n'
            '    .reset_index())',
            code,
        )
        self.assertNoAggregationDispatch(code)

    def test_aggregation_post_processing_is_written_out(self):
        # The query/sort/limit that run after the aggregation are pure config
        # — they used to send the whole node back to the embedded helper.
        ir = self._single_node_ir("aggregation", "Agg", {
            "group_by": ["grp"],
            "aggregation_rules": [{"column": "val", "operation": "sum"}],
            "post_aggregation_filter": "val_sum > 10",
            "sort_column": "val_sum", "sort_descending": True, "limit_rows": 5,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn(
            'agg_df = agg_df.query("val_sum > 10", engine="numexpr")'
            '.sort_values(by="val_sum", ascending=False).head(5).reset_index(drop=True)',
            code,
        )
        self.assertNoAggregationDispatch(code)

    def test_aggregation_calculated_columns_are_written_out(self):
        # _eval_custom_expression is one df.eval call, so the expression
        # travels as itself.
        ir = self._single_node_ir("aggregation", "Agg", {
            "group_by": ["grp"],
            "custom_expressions": [{"output_column": "margin", "expression": "revenue - cost"}],
            "aggregation_rules": [{"column": "margin", "operation": "sum"}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("agg_df = csv_df.copy()", code)
        self.assertIn('agg_df["margin"] = agg_df.eval("revenue - cost", engine="numexpr")', code)
        self.assertNoAggregationDispatch(code)

    def test_aggregation_time_bucket_keeps_only_the_dtype_check(self):
        # Whether a column can carry date buckets is a question about the
        # data, so that one check stays; the rest is written out.
        ir = self._single_node_ir("aggregation", "Agg", {
            "group_by": ["grp"], "time_bucket_column": "day", "time_bucket": "month",
            "aggregation_rules": [{"column": "val", "operation": "sum"}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _validate_time_bucket_column(", code)
        self.assertIn('_validate_time_bucket_column(agg_df, "day")', code)
        self.assertIn('pd.Grouper(key="day", freq="MS")', code)
        self.assertNoAggregationDispatch(code)
        self.assertNotIn("def _run_pivot(", code)

    def test_pivot_aggregation_keeps_only_the_pivot_helper(self):
        # pd.pivot_table's column layout comes from the values present, and
        # _flatten_columns names whatever came out — no fixed expression to
        # write instead. Everything around it still goes.
        ir = self._single_node_ir("aggregation", "Agg", {
            "pivot_mode": True,
            "pivot_rows": ["grp"], "pivot_columns": ["cat"], "pivot_values": ["val"],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _run_pivot(", code)
        self.assertIn("def _flatten_columns(", code)
        self.assertIn("agg_df = _run_pivot(csv_df, agg_pivot_params)", code)
        self.assertNoAggregationDispatch(code)
        self.assertNotIn("def _validate_time_bucket_column(", code)

    def test_aggregation_the_node_rejects_falls_back_to_the_real_helper(self):
        # An operation the node doesn't support must raise the node's own
        # error, not a hand-rolled approximation of it.
        ir = self._single_node_ir("aggregation", "Agg", {
            "group_by": ["grp"],
            "aggregation_rules": [{"column": "val", "operation": "kurtosis"}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_aggregation(", code)
        self.assertIn("agg_df = run_aggregation(csv_df,", code)

    def test_aggregation_without_group_by_falls_back(self):
        # "Provide at least one group_by column" is the node's error.
        ir = self._single_node_ir("aggregation", "Agg", {
            "aggregation_rules": [{"column": "val", "operation": "sum"}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_aggregation(", code)
        self.assertIn("agg_df = run_aggregation(csv_df,", code)

    def test_simple_split_data_skips_embedded_helper(self):
        ir = self._single_node_ir("split_data", "Split", {"test_size": 0.3, "random_state": 7})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def run_split_data(", code)
        self.assertIn("from sklearn.model_selection import train_test_split", code)
        self.assertIn("split_train_df, split_test_df = train_test_split(csv_df,", code)

    def test_complex_split_data_still_uses_embedded_helper(self):
        ir = self._single_node_ir("split_data", "Split", {
            "stratify_mode": "column", "stratify_column": "label",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_split_data(", code)
        self.assertIn("split_train_df, split_test_df = run_split_data(csv_df,", code)

    def test_clustering_exports_real_code_not_a_placeholder(self):
        # Reported live: a K-Means node exported as
        #   "# clustering: exported as a placeholder"
        #   k_means_cluster_df = customer_segmen_df.copy()
        # execute_clustering is pure apart from the upstream ml_config lookup,
        # so there was nothing to stop it being embedded for real.
        ir = self._single_node_ir("clustering", "K-Means Cluster", {
            "algorithm": "kmeans", "n_clusters": 3, "random_state": 42,
            "feature_columns": ["spend", "visits"], "cluster_label_column": "cluster",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("exported as a placeholder", code)
        # The estimator is written out with the arguments this node set, and
        # nothing else: no builder, no config-payload assembly.
        self.assertIn("k_means_cluster_model = KMeans(n_clusters=3, random_state=42)",
                      code)
        self.assertIn("k_means_cluster_model.fit_predict(k_means_cluster_X)", code)
        self.assertIn("silhouette_score", code)
        for name in ("run_clustering", "_build_clusterer", "_compute_cluster_metrics",
                     "_cluster_config_from_form", "_numeric_feature_columns",
                     "_normalize_algorithm"):
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("clustering_form_data", code)
        # sklearn estimators the embedded _build_clusterer instantiates.
        self.assertIn("from sklearn.cluster import KMeans", code)
        self.assertIn("from sklearn.preprocessing import StandardScaler", code)
        compile(code, "<generated>", "exec")

    def test_clustering_bakes_upstream_features_from_the_ir(self):
        # clustering.py resolves its feature list by walking parents for an
        # ml_config; that needs NodeItem rows, so ir.py resolves it at export
        # time. Without the baked list the script would silently fall back to
        # "every numeric column" and cluster on a different feature set.
        ir = self._single_node_ir("clustering", "Cluster", {
            "algorithm": "kmeans", "n_clusters": 2,
            "_upstream_features": ["spend", "visits"],
        })
        code = build_generated_python(ir, emit_plan(ir))
        # The list is used directly rather than threaded through a call.
        self.assertIn("if c in csv_df.columns", code)
        # The synthetic param itself must not leak into the form_data literal.
        self.assertNotIn("_upstream_features':", code)
        # The resolved list is baked straight into the column selection.
        self.assertIn('["spend", "visits"]', code)

    def test_clustering_helper_block_runs_without_django(self):
        # The three compute-path functions taking a NodeItem are re-expressed
        # in _EXTRA_SOURCE. Executing the block against exactly the namespace
        # the export builds — no Django, no Wagtail — is what proves it: an
        # `Optional[NodeItem]` annotation would raise NameError right here,
        # since the export has no future-annotations import and so evaluates
        # annotations at def time.
        import math
        import sys
        import typing

        import numpy as np
        import pandas as pd
        import sklearn
        from sklearn.cluster import AgglomerativeClustering, Birch, DBSCAN, KMeans
        from sklearn.metrics import (
            calinski_harabasz_score,
            davies_bouldin_score,
            silhouette_score,
        )
        from sklearn.preprocessing import StandardScaler

        from node_editor.save_code.embedded_helpers import helper_block

        block = helper_block("clustering")
        ns = {
            "math": math, "np": np, "pd": pd, "sklearn": sklearn,
            "AgglomerativeClustering": AgglomerativeClustering, "Birch": Birch,
            "DBSCAN": DBSCAN, "KMeans": KMeans, "StandardScaler": StandardScaler,
            "calinski_harabasz_score": calinski_harabasz_score,
            "davies_bouldin_score": davies_bouldin_score,
            "silhouette_score": silhouette_score,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(block, "<block>", "exec"), ns)
        self.assertIn("run_clustering", ns)

        # And it actually clusters, with no django/wagtail import pulled in by
        # the block itself.
        before = {m for m in sys.modules if m.startswith(("django", "wagtail"))}
        df = pd.DataFrame({
            "id": list("abcdef"),
            "x": [0.0, 0.1, 0.2, 9.0, 9.1, 9.2],
            "y": [0.0, 0.1, 0.2, 9.0, 9.1, 9.2],
        })
        out, config, metrics = ns["run_clustering"](
            df, {"algorithm": "kmeans", "n_clusters": 2, "random_state": 0, "id_column": "id"},
        )
        self.assertEqual(metrics["n_clusters"], 2)
        self.assertEqual(sorted(metrics["cluster_sizes"].values()), [3, 3])
        self.assertEqual(config["feature_columns"], ["x", "y"])
        self.assertEqual(config["passthrough_columns"], ["id"])
        self.assertIn("cluster", out.columns)
        self.assertEqual(len(out), 6)
        self.assertEqual({m for m in sys.modules if m.startswith(("django", "wagtail"))}, before)

    def test_clustering_form_data_drops_other_algorithms_settings(self):
        # The node panel writes every field on every save, so a kmeans node
        # arrives carrying eps / linkage / threshold / min_samples /
        # branching_factor / distance_threshold — settings its algorithm's
        # branch never reads — plus `theme`, which no code path reads at all.
        params = {
            "algorithm": "kmeans", "n_clusters": 3, "random_state": 42, "max_iter": 300,
            "kmeans_algorithm": "lloyd", "scale_features": True,
            "feature_columns": ["a", "b"], "cluster_label_column": "segment",
            "id_column": None, "exclude_columns": [],
            # Other algorithms' settings, plus a chart-only field.
            "eps": 0.5, "metric": "euclidean", "linkage": "ward", "threshold": 0.5,
            "min_samples": 5, "branching_factor": 50, "distance_threshold": None,
            "theme": "plotly_dark",
        }
        code = build_generated_python(
            self._single_node_ir("clustering", "Cluster", params), None,
        )
        # Resolving the form at export time means another algorithm's
        # settings never reach the script at all — nor does the chart theme.
        for gone in ("eps", "linkage", "branching_factor", "distance_threshold",
                     "plotly_dark"):
            self.assertNotIn(gone, code)
        # ...while the settings kmeans does use are visible as the estimator's
        # own arguments and the surrounding code.
        self.assertIn("cluster_model = KMeans(n_clusters=3, random_state=42)", code)
        self.assertIn('["a", "b"]', code)
        self.assertIn('cluster_df["segment"] = cluster_labels', code)
        self.assertIn("StandardScaler()", code)
        # max_iter=300 is KMeans's own default, so it isn't worth writing down;
        # and only the estimator this node builds is imported.
        self.assertNotIn("max_iter", code)
        self.assertIn("from sklearn.cluster import KMeans", code)
        self.assertNotIn("AgglomerativeClustering", code)

    def test_clustering_key_tables_match_the_real_module(self):
        # Guards the tables above against clustering.py growing a new param:
        # re-derives, from the real module's AST, every form_data key each
        # algorithm's branch of _build_clusterer / _cluster_config_from_form
        # reads, and every key the shared helpers read.
        import ast
        import inspect

        from node_editor.utils.machine_learning import clustering as mod
        from node_editor.save_code.emitters import (
            _CLUSTERING_ALGO_KEYS,
            _CLUSTERING_COMMON_KEYS,
        )

        tree = ast.parse(inspect.getsource(mod))
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

        def keys_read(node):
            """form_data keys pulled out by _pick/_int_param/_float_param/.get."""
            found = set()
            for c in ast.walk(node):
                if not isinstance(c, ast.Call):
                    continue
                is_pick = (
                    isinstance(c.func, ast.Name)
                    and c.func.id in ("_pick", "_int_param", "_float_param")
                    and c.args and isinstance(c.args[0], ast.Name)
                    and c.args[0].id == "form_data"
                )
                if is_pick:
                    found.update(
                        a.value for a in c.args[1:]
                        if isinstance(a, ast.Constant) and isinstance(a.value, str)
                    )
                elif (
                    isinstance(c.func, ast.Attribute) and c.func.attr == "get"
                    and isinstance(c.func.value, ast.Name)
                    and c.func.value.id == "form_data"
                    and c.args and isinstance(c.args[0], ast.Constant)
                ):
                    found.add(c.args[0].value)
            return found

        # Keys read outside the two algorithm-dispatching functions.
        shared = set()
        for name in ("_id_column", "_ignored_columns", "_resolve_feature_columns",
                     "_cluster_label_name", "execute_clustering"):
            shared |= keys_read(funcs[name])
        self.assertEqual(
            shared, set(_CLUSTERING_COMMON_KEYS),
            "_CLUSTERING_COMMON_KEYS is out of sync with clustering.py",
        )

        # Every algorithm-specific key must be claimed by exactly the branches
        # that read it — i.e. the union of the per-algorithm tables has to be
        # exactly what the two dispatching functions read.
        dispatch = keys_read(funcs["_build_clusterer"]) | keys_read(funcs["_cluster_config_from_form"])
        union = set().union(*_CLUSTERING_ALGO_KEYS.values())
        self.assertEqual(
            dispatch - shared, union - shared,
            "_CLUSTERING_ALGO_KEYS is out of sync with clustering.py",
        )

    def test_clustering_trimmed_form_data_matches_the_live_node(self):
        # Trimming is only safe if the node produces the same result from the
        # trimmed config as from the full one. Run the real execute_clustering
        # both ways and require identical labels, config and metrics.
        import pandas as pd

        from node_editor.save_code.emitters import _clustering_form_data
        from node_editor.utils.machine_learning.clustering import execute_clustering

        df = pd.DataFrame({
            "id": list("abcdef"),
            "a": [0.0, 0.1, 0.2, 9.0, 9.1, 9.2],
            "b": [0.0, 0.1, 0.2, 9.0, 9.1, 9.2],
        })
        full_by_algo = {
            "kmeans": {"algorithm": "kmeans", "n_clusters": 2, "random_state": 0},
            "dbscan": {"algorithm": "dbscan", "eps": 0.5, "min_samples": 2},
            "agglomerative": {"algorithm": "agglomerative", "n_clusters": 2, "linkage": "ward"},
            "birch": {"algorithm": "birch", "threshold": 0.5, "n_clusters": 2},
        }
        noise = {
            "eps": 0.5, "metric": "euclidean", "linkage": "ward", "threshold": 0.5,
            "min_samples": 5, "branching_factor": 50, "distance_threshold": None,
            "n_clusters": 2, "random_state": 0, "max_iter": 300,
            "kmeans_algorithm": "lloyd", "theme": "plotly_dark",
        }
        for algo, own in full_by_algo.items():
            with self.subTest(algo):
                full = {**noise, **own, "id_column": "id", "scale_features": True}
                trimmed = _clustering_form_data(full)
                self.assertLess(len(trimmed), len(full))
                a = execute_clustering(df.copy(), dict(full), None)
                b = execute_clustering(df.copy(), dict(trimmed), None)
                self.assertEqual(
                    a["output_df"]["cluster"].tolist(), b["output_df"]["cluster"].tolist()
                )
                self.assertEqual(a["cluster_config"], b["cluster_config"])
                self.assertEqual(a["cluster_metrics"], b["cluster_metrics"])

    def test_clustering_unknown_algorithm_keeps_full_form_data(self):
        # An algorithm the node would reject can't be narrowed, so everything
        # is passed through and the export raises the identical error.
        from node_editor.save_code.emitters import _clustering_form_data
        full = {"algorithm": "kmedoids", "eps": 0.5, "linkage": "ward", "theme": "x"}
        self.assertEqual(_clustering_form_data(full), full)

    FEATURE_SELECT_HELPER_NAMES = (
        "run_feature_schema", "_detect_task_type", "_validate_schema_columns",
        "_schema_feature_columns", "_explicit_feature_columns", "_ignored_columns",
        "_normalize_task_type", "_json_safe",
    )

    def assertNoFeatureSelectHelpers(self, code):
        for name in self.FEATURE_SELECT_HELPER_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("schema_form_data", code)

    def test_feature_select_exports_real_schema_code(self):
        # Reported live: the node exported only its raw form fields plus
        #   feature_select_df = split_data_df.copy()  # schema only
        # which was misleading as well as inert — an empty feature_columns
        # means "use every column except target/passthrough/ignored", not "no
        # features", and task_type "auto" is inferred from the target's values.
        # Both are now written out: reading the form is settled at export
        # time, and only the two questions about the data survive.
        ir = self._single_node_ir("feature_select", "Feature Select", {
            "target_column": "churned", "feature_columns": [], "task_type": "auto",
            "id_column": "customer_id", "exclude_columns": [],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("schema only", code)
        self.assertNotIn("feature_select_feature_columns = []", code)
        # "use every column except target/passthrough/ignored"...
        self.assertIn(
            'feature_select_candidates = [str(c) for c in feature_select_df.columns '
            'if str(c) not in {"churned", "customer_id"}]',
            code,
        )
        self.assertIn("feature_select_features = feature_select_candidates", code)
        # ...and the task type read off the target's own values.
        self.assertIn('feature_select_target_values = feature_select_df["churned"]', code)
        self.assertIn(
            "elif feature_select_target_values.nunique() <= 20 "
            "and (feature_select_target_values % 1 == 0).all():",
            code,
        )
        self.assertIn('"task_type": feature_select_task_type,', code)
        # Schema node: the frame is referenced, not copied — the live node
        # hands its parent's parquet straight through.
        self.assertIn("feature_select_df = csv_df  # schema node:", code)
        self.assertNoFeatureSelectHelpers(code)
        compile(code, "<generated>", "exec")

    def test_feature_select_with_an_explicit_task_needs_no_detection(self):
        # Naming the task type answers the only question the form couldn't,
        # so nothing has to look at the target's values at all.
        ir = self._single_node_ir("feature_select", "Feature Select", {
            "target_column": "churned", "task_type": "regression",
            "feature_columns": ["age", "tenure"],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('"task_type": "regression",', code)
        self.assertNotIn("target_values", code)
        self.assertIn(
            'feature_select_features = [str(c) for c in ["age", "tenure"] '
            'if str(c) in feature_select_df.columns and str(c) != "churned"]',
            code,
        )
        self.assertNoFeatureSelectHelpers(code)

    def test_feature_select_guards_only_the_columns_it_was_given(self):
        # _validate_schema_columns checks passthrough and ignored columns;
        # with neither configured there is nothing to check but the target.
        bare = self._single_node_ir("feature_select", "Feature Select", {
            "target_column": "churned", "task_type": "classification",
        })
        bare_code = build_generated_python(bare, emit_plan(bare))
        self.assertIn('if "churned" not in feature_select_df.columns:', bare_code)
        self.assertNotIn("passthrough column not found", bare_code)
        self.assertNotIn("ignored column not found", bare_code)

        full = self._single_node_ir("feature_select", "Feature Select", {
            "target_column": "churned", "task_type": "classification",
            "id_column": "customer_id", "exclude_columns": ["notes"],
        })
        full_code = build_generated_python(full, emit_plan(full))
        self.assertIn("passthrough column not found", full_code)
        self.assertIn("ignored column not found", full_code)

    def test_feature_select_without_a_target_falls_back(self):
        # "target_column is required." is the node's error, and nothing in the
        # form or the ancestor ml_config answers it.
        ir = self._single_node_ir("feature_select", "Feature Select", {"task_type": "auto"})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_feature_schema(", code)
        self.assertIn("feature_select_ml_config = run_feature_schema(", code)

    def test_feature_select_matches_the_live_node(self):
        # The two results the placeholder could not produce are both
        # data-dependent, so they have to be computed in the script.
        import math
        import typing

        import numpy as np
        import pandas as pd

        from node_editor.save_code.embedded_helpers import helper_block
        from node_editor.utils.machine_learning.feature_select import (
            execute_feature_schema,
        )

        block = helper_block("feature_select")
        ns = {"math": math, "np": np, "pd": pd,
              **{n: getattr(typing, n) for n in
                 ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")}}
        exec(compile(block, "<block>", "exec"), ns)
        run_feature_schema = ns["run_feature_schema"]

        df = pd.DataFrame({
            "customer_id": [f"C{i}" for i in range(6)],
            "age": [21, 34, 45, 23, 51, 62],
            "region": list("NSEWNS"),
            "churned": [0, 1, 0, 1, 0, 1],
            "lifetime_value": [100.0, 250.5, 80.25, 190.0, 410.75, 95.5],
        })
        # execute_feature_schema always walks parents for the task type, and
        # _find_upstream_ml_config does node_item.parent with no None guard —
        # so it needs a node with no parent, which is what the export's
        # upstream_target=None / upstream_task_type=None stands for.
        no_parent = type("_NoParentNode", (), {"parent": None})()

        cases = {
            "auto picks classification": {
                "target_column": "churned", "feature_columns": [], "task_type": "auto",
                "id_column": "customer_id",
            },
            "auto picks regression": {
                "target_column": "lifetime_value", "task_type": "auto",
                "id_column": "customer_id",
            },
            "explicit feature list": {
                "target_column": "churned", "feature_columns": ["age"],
                "task_type": "classification",
            },
            "excluded columns": {
                "target_column": "churned", "task_type": "auto",
                "exclude_columns": ["region", "lifetime_value"],
            },
            "string target": {"target_column": "region", "task_type": "auto"},
        }
        for label, params in cases.items():
            with self.subTest(label):
                live = execute_feature_schema(df.copy(), dict(params), no_parent)["ml_config"]
                self.assertEqual(run_feature_schema(df.copy(), dict(params)), live)

        errors = {
            "missing target": {"feature_columns": ["age"]},
            "target not in frame": {"target_column": "nope"},
            "feature not in frame": {"target_column": "churned", "feature_columns": ["ghost"]},
            "feature_columns not a list": {"target_column": "churned", "feature_columns": "age,x"},
            "id column not in frame": {"target_column": "churned", "id_column": "ghost"},
        }
        for label, params in errors.items():
            with self.subTest(label):
                with self.assertRaises(ValueError) as live_exc:
                    execute_feature_schema(df.copy(), dict(params), no_parent)
                with self.assertRaises(ValueError) as exp_exc:
                    run_feature_schema(df.copy(), dict(params))
                self.assertEqual(str(exp_exc.exception), str(live_exc.exception))

    def test_feature_select_bakes_upstream_target_from_the_ir(self):
        # A node leaving target_column blank relies on an ancestor ml_config.
        # ir.py resolves that at export time; without it the script would raise
        # "target_column is required." on a node the editor runs fine.
        ir = self._single_node_ir("feature_select", "Feature Select", {
            "task_type": "auto",
            "_upstream_target": "churned",
            "_upstream_task_type": "classification",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('"target_column": "churned",', code)
        self.assertNotIn("_upstream_target", code)
        self.assertNotIn("def run_feature_schema(", code)
        # A form that says "auto" outright keeps detection, ancestor or not —
        # _schema_resolve_task_type reads the form first and "auto" is a
        # value, so the ancestor's task type never gets a look in.
        self.assertIn('feature_select_target_values = feature_select_df["churned"]', code)

        # With no task_type on the form at all, the ancestor's does answer it.
        inherited = self._single_node_ir("feature_select", "Feature Select", {
            "_upstream_target": "churned",
            "_upstream_task_type": "classification",
        })
        inherited_code = build_generated_python(inherited, emit_plan(inherited))
        self.assertIn('"task_type": "classification",', inherited_code)
        self.assertNotIn("target_values", inherited_code)

    def test_imports_are_not_duplicated_across_blocks(self):
        # preprocess and clustering both need math; a line must appear once,
        # at the earliest cell that needs it.
        ir = {
            "workflow_id": 45,
            "workflow_name": "two-ml-blocks",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "preprocess", "name": "Prep", "node_id": 2, "node_type": "ml", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "clustering", "name": "Cluster", "node_id": 3, "node_type": "ml", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"target_column": "churned", "task_type": "auto"},
                "c": {"algorithm": "kmeans", "n_clusters": 2},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        plan = emit_plan(ir)
        code = build_generated_python(ir, plan)
        self.assertEqual(code.count("import math"), 1)
        self.assertEqual(code.count("import numpy as np"), 1)
        cells = [c for c in build_notebook(ir, plan)["cells"] if c["cell_type"] == "code"]
        notebook_src = "".join("".join(c["source"]) for c in cells)
        self.assertEqual(notebook_src.count("import math"), 1)
        compile(code, "<generated>", "exec")

    def _block_namespace(self, ntype, selector=None):
        """Exactly the namespace the export builds for one embedded block."""
        import lightgbm as lgb
        from lightgbm import LGBMClassifier, LGBMRegressor
        from sklearn.metrics import (
            accuracy_score, average_precision_score, confusion_matrix, f1_score,
            mean_absolute_error, mean_squared_error, precision_score, r2_score,
            recall_score, roc_auc_score,
        )

        from node_editor.save_code.embedded_helpers import helper_block

        ns = self._preprocess_block_namespace(selector=frozenset())
        ns.update({
            "lgb": lgb, "LGBMClassifier": LGBMClassifier, "LGBMRegressor": LGBMRegressor,
            "accuracy_score": accuracy_score,
            "average_precision_score": average_precision_score,
            "confusion_matrix": confusion_matrix, "f1_score": f1_score,
            "mean_absolute_error": mean_absolute_error,
            "mean_squared_error": mean_squared_error, "precision_score": precision_score,
            "r2_score": r2_score, "recall_score": recall_score,
            "roc_auc_score": roc_auc_score,
        })
        exec(compile(helper_block(ntype, selector), f"<{ntype}>", "exec"), ns)
        return ns

    def _preprocess_block_namespace(self, selector=None):
        """Exactly the namespace the export builds for the preprocess block."""
        import math
        import re
        import typing
        from collections import defaultdict
        from functools import partial

        import numpy as np
        import pandas as pd
        import sklearn
        from sklearn.base import BaseEstimator, TransformerMixin
        from sklearn.compose import ColumnTransformer
        from sklearn.feature_selection import (
            SelectKBest, SelectPercentile, VarianceThreshold,
            f_classif, f_regression, mutual_info_classif, mutual_info_regression,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import (
            LabelEncoder, MinMaxScaler, OneHotEncoder, OrdinalEncoder,
            RobustScaler, StandardScaler,
        )

        from node_editor.save_code.embedded_helpers import helper_block

        ns = {
            "math": math, "re": re, "np": np, "pd": pd, "sklearn": sklearn,
            "defaultdict": defaultdict, "partial": partial,
            "BaseEstimator": BaseEstimator, "TransformerMixin": TransformerMixin,
            "ColumnTransformer": ColumnTransformer, "Pipeline": Pipeline,
            "SelectKBest": SelectKBest, "SelectPercentile": SelectPercentile,
            "VarianceThreshold": VarianceThreshold, "f_classif": f_classif,
            "f_regression": f_regression, "mutual_info_classif": mutual_info_classif,
            "mutual_info_regression": mutual_info_regression,
            "LabelEncoder": LabelEncoder, "MinMaxScaler": MinMaxScaler,
            "OneHotEncoder": OneHotEncoder, "OrdinalEncoder": OrdinalEncoder,
            "RobustScaler": RobustScaler, "StandardScaler": StandardScaler,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(helper_block("preprocess", selector), "<block>", "exec"), ns)
        return ns

    # What _apply_feature_selection reaches only past its "none" branch, and
    # the encoder _build_encoder_step only ever constructs for "label".
    PREPROCESS_SELECTION_NAMES = (
        "_build_feature_selector", "_resolve_score_func", "_target_for_scoring",
        "_feature_scores", "_json_safe", "_normalize_random_state",
    )

    # The generic layer the export used to carry to do its preprocessing.
    PREPROCESS_RUNTIME_NAMES = (
        "run_fit_preprocess", "_build_fitting_pipeline", "_build_numeric_pipeline",
        "_build_encoder_step", "_build_categorical_pipeline_for_encoder",
        "_categorical_encoders_map", "_normalize_encoder_name", "_numeric_scaler",
        "_split_column_types", "_assemble_output_frame", "_output_feature_names",
        "_encode_target", "_build_column_mapping", "_preprocess_config_from_form",
        "_resolve_feature_columns", "_resolve_target_column", "_build_ml_config",
    )

    def assertNoPreprocessRuntime(self, code):
        for name in self.PREPROCESS_RUNTIME_NAMES:
            self.assertNotIn(f"def {name}(", code)
        # ...nor the comments that named the application's own execution path.
        self.assertNotIn("execute_fit_preprocess", code)
        self.assertNotIn("Wagtail Document", code)
        self.assertNotIn("preprocess_form_data", code)

    def _preprocess_ir(self, params):
        """read_csv -> feature_select -> preprocess, so ml_config is a variable."""
        return {
            "workflow_id": 60,
            "workflow_name": "preprocess-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "feature_select", "name": "Feature Select", "node_id": 2, "node_type": "ml", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "preprocess", "name": "Preprocess", "node_id": 3, "node_type": "ml", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"target_column": "churned", "task_type": "classification"},
                "c": dict(params, _ml_config_html_id="b"),
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }

    def test_preprocess_exports_the_transformations_it_was_configured_with(self):
        # The export should read as the preprocessing this workflow performed,
        # not as how Ruzivoflow implements preprocessing: the scaler and the
        # encoder it was given, constructed and fitted directly.
        ir = self._preprocess_ir({
            "numeric_scaler": "standard", "categorical_encoder": "onehot",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("exported as a placeholder", code)
        self.assertIn('preprocess_transformers.append(("num", '
                      'Pipeline([("scaler", StandardScaler())]), preprocess_numeric))', code)
        self.assertIn('OneHotEncoder(handle_unknown="infrequent_if_exist", '
                      'sparse_output=False)', code)
        self.assertIn("preprocess_pipeline.fit(preprocess_X)", code)
        # It reads its schema from the variable Feature Select assigned.
        self.assertIn('preprocess_target = feature_select_ml_config["target_column"]', code)
        # The fitted objects survive, because Evaluate and Predict transform
        # new rows with them.
        self.assertIn('"pipeline": preprocess_pipeline,', code)
        self.assertIn('"target_encoder": preprocess_target_encoder,', code)
        self.assertNoPreprocessRuntime(code)
        compile(code, "<generated>", "exec")

    def test_preprocess_imports_only_the_estimators_it_constructs(self):
        # The sklearn imports used to be keyed off run_fit_preprocess, so a
        # written-out node referenced ColumnTransformer with nothing importing
        # it. They are scanned per name now.
        ir = self._preprocess_ir({
            "numeric_scaler": "none", "categorical_encoder": "none",
            "drop_constant": False,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("from sklearn.compose import ColumnTransformer", code)
        self.assertIn("from sklearn.pipeline import Pipeline", code)
        self.assertIn("from sklearn.preprocessing import LabelEncoder", code)
        # Nothing here scales, encodes or thresholds variance.
        self.assertNotIn("StandardScaler", code)
        self.assertNotIn("OneHotEncoder", code)
        self.assertNotIn("VarianceThreshold", code)
        self.assertNotIn("SelectKBest", code)
        compile(code, "<generated>", "exec")

    def test_preprocess_with_no_transformations_says_so(self):
        # Reported live: a node with every option off still exported the whole
        # implementation. It is NOT a no-op — an encoder of "none" gives a
        # column no transformer, so ColumnTransformer's remainder="drop"
        # leaves it out — but what it does is a few lines, not five hundred.
        ir = self._preprocess_ir({
            "numeric_scaler": "none", "categorical_encoder": "none",
            "selection_method": "none", "drop_constant": False,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('preprocess_transformers.append(("num", "passthrough", '
                      "preprocess_numeric))", code)
        self.assertIn('remainder="drop"', code)
        self.assertIn("categorical_encoder=none", code)
        self.assertNoPreprocessRuntime(code)
        compile(code, "<generated>", "exec")

    def test_preprocess_emits_only_the_encoders_it_can_produce(self):
        for label, params, present, absent in (
            ("ordinal only", {"categorical_encoder": "ordinal"},
             ("OrdinalEncoder(",), ("OneHotEncoder(", "_CategoricalLabelEncoder(")),
            ("label only", {"categorical_encoder": "label"},
             ("_CategoricalLabelEncoder()", "class _CategoricalLabelEncoder("),
             ("OneHotEncoder(", "OrdinalEncoder(")),
            ("onehot with an ordinal override",
             {"categorical_encoder": "onehot", "categorical_encoders": {"city": "ordinal"}},
             ("OneHotEncoder(", "OrdinalEncoder("), ("_CategoricalLabelEncoder(",)),
        ):
            with self.subTest(label):
                ir = self._preprocess_ir(params)
                code = build_generated_python(ir, emit_plan(ir))
                for name in present:
                    self.assertIn(name, code)
                for name in absent:
                    self.assertNotIn(name, code)
                self.assertNoPreprocessRuntime(code)
                compile(code, "<generated>", "exec")

    def test_preprocess_label_encoder_brings_only_its_own_class(self):
        # The one estimator sklearn doesn't ship. It must arrive on its own,
        # not drag the fit path back in with it.
        ir = self._preprocess_ir({"categorical_encoder": "label"})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("class _CategoricalLabelEncoder(", code)
        self.assertIn("from sklearn.base import BaseEstimator, TransformerMixin", code)
        self.assertNoPreprocessRuntime(code)
        compile(code, "<generated>", "exec")

    def test_preprocess_drop_constant_emits_the_variance_step(self):
        on = self._preprocess_ir({
            "categorical_encoder": "onehot", "drop_constant": True,
            "variance_threshold": 0.0,
        })
        on_code = build_generated_python(on, emit_plan(on))
        self.assertIn('preprocess_steps.append(("variance", '
                      "VarianceThreshold(threshold=0.0)))", on_code)
        self.assertIn('preprocess_pipeline.named_steps["variance"].get_support()', on_code)

        off = self._preprocess_ir({
            "categorical_encoder": "onehot", "drop_constant": False,
        })
        off_code = build_generated_python(off, emit_plan(off))
        self.assertNotIn("VarianceThreshold(", off_code)

    def test_preprocess_with_feature_selection_keeps_the_real_helper(self):
        # Univariate selection is logic rather than a setting, so that one
        # configuration still hands the raw config to run_fit_preprocess.
        ir = self._preprocess_ir({
            "categorical_encoder": "onehot", "selection_method": "select_k_best", "k": 5,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_fit_preprocess(", code)
        self.assertIn("preprocess_df, preprocess_preprocessor = run_fit_preprocess(", code)
        self.assertIn("def _build_feature_selector(", code)
        compile(code, "<generated>", "exec")

    def test_preprocess_without_an_upstream_schema_keeps_the_real_helper(self):
        # Nothing supplies an ml_config, so there is no target or feature list
        # to write anything against — run_fit_preprocess raises saying so,
        # which beats a KeyError on an empty dict.
        ir = self._single_node_ir("preprocess", "Preprocess", {
            "categorical_encoder": "onehot",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_fit_preprocess(", code)
        self.assertNotIn('{}["target_column"]', code)
        compile(code, "<generated>", "exec")

    def test_preprocess_matches_the_live_node(self):
        import numpy as np
        import pandas as pd

        from node_editor.utils.machine_learning.preprocess import execute_fit_preprocess

        run_fit_preprocess = self._preprocess_block_namespace()["run_fit_preprocess"]

        rng = np.random.default_rng(11)
        df = pd.DataFrame({
            "customer_id": [f"C{i}" for i in range(40)],
            "age": rng.integers(18, 70, 40),
            "monthly_spend": rng.normal(40, 12, 40).round(2),
            "constant_col": [1.0] * 40,          # exercises VarianceThreshold
            "region": rng.choice(["EU", "US", "APAC"], 40),
            "plan_tier": rng.choice(["basic", "pro"], 40),
            "churned": rng.integers(0, 2, 40),
            "revenue": rng.normal(500, 120, 40).round(2),
        })
        features = ["age", "monthly_spend", "constant_col", "region", "plan_tier"]
        clf = {"target_column": "churned", "task_type": "classification",
               "selected_features": features, "passthrough_columns": ["customer_id"]}
        reg = {**clf, "target_column": "revenue", "task_type": "regression"}

        cases = {
            "onehot + standard": (clf, {"numeric_scaler": "standard", "categorical_encoder": "onehot"}),
            "ordinal + robust": (clf, {"numeric_scaler": "robust", "categorical_encoder": "ordinal"}),
            "label + minmax": (clf, {"numeric_scaler": "minmax", "categorical_encoder": "label"}),
            "no encoder or scaler": (clf, {"numeric_scaler": "none", "categorical_encoder": "none"}),
            "per-column encoders": (clf, {
                "numeric_scaler": "standard", "categorical_encoder": "onehot",
                "categorical_encoders": {"region": "ordinal", "plan_tier": "label"},
            }),
            "keeps constant column": (clf, {"categorical_encoder": "onehot", "drop_constant": False}),
            "select_k_best": (clf, {"numeric_scaler": "standard", "categorical_encoder": "onehot",
                                    "selection_method": "select_k_best", "k": 4}),
            "select_percentile": (clf, {"numeric_scaler": "standard", "categorical_encoder": "onehot",
                                        "selection_method": "select_percentile", "percentile": 50}),
            "seeded mutual_info": (clf, {"categorical_encoder": "onehot",
                                         "selection_method": "select_k_best", "k": 3,
                                         "score_func": "mutual_info_classif", "random_state": 7}),
            "regression": (reg, {"numeric_scaler": "standard", "categorical_encoder": "onehot",
                                 "selection_method": "select_k_best", "k": 4}),
            "target left unencoded": (clf, {"categorical_encoder": "onehot", "encode_target": False}),
        }
        # execute_fit_preprocess resolves ml_config by walking parent NodeItems.
        def stub(ml_config):
            parent = type("P", (), {"response_data": {"ml_config": ml_config}, "parent": None})()
            return type("N", (), {"parent": parent})()

        # The fitted estimators are object identities, not comparable by value.
        def comparable(artifact):
            return {k: v for k, v in artifact.items()
                    if k not in ("pipeline", "feature_selector", "target_encoder")}

        for label, (ml_config, params) in cases.items():
            with self.subTest(label):
                live_df, live_art = execute_fit_preprocess(
                    df.copy(), dict(params), stub(ml_config),
                )
                exp_df, exp_art = run_fit_preprocess(df.copy(), dict(params), dict(ml_config))
                pd.testing.assert_frame_equal(exp_df, live_df)
                self.assertEqual(comparable(exp_art), comparable(live_art))

        errors = {
            "no target": ({"task_type": "classification", "selected_features": features}, {}),
            "target not in frame": ({"target_column": "ghost", "task_type": "classification",
                                     "selected_features": features}, {}),
            "task_type still auto": ({"target_column": "churned", "task_type": "auto",
                                      "selected_features": features}, {}),
            "no selected_features": ({"target_column": "churned",
                                      "task_type": "classification"}, {}),
            "features match nothing": ({"target_column": "churned", "task_type": "classification",
                                        "selected_features": ["ghost"]}, {}),
            "unknown score_func": (clf, {"selection_method": "select_k_best", "score_func": "nope"}),
            "regression score on classification": (
                clf, {"selection_method": "select_k_best", "score_func": "f_regression"}),
            "k below 1": (clf, {"selection_method": "select_k_best", "k": 0}),
            "non-numeric variance_threshold": (clf, {"variance_threshold": "abc"}),
        }
        for label, (ml_config, params) in errors.items():
            with self.subTest(label):
                base = {"categorical_encoder": "onehot", **params}
                with self.assertRaises(ValueError) as live_exc:
                    execute_fit_preprocess(df.copy(), dict(base), stub(ml_config))
                with self.assertRaises(ValueError) as exp_exc:
                    run_fit_preprocess(df.copy(), dict(base), dict(ml_config))
                self.assertEqual(str(exp_exc.exception), str(live_exc.exception))

    def test_preprocess_threads_the_live_ml_config_variable(self):
        # ml_config is data-dependent (Feature Selection derives
        # selected_features from the frame), so the export must reference the
        # variable that node assigns rather than freeze a copy from the DB.
        ir = {
            "workflow_id": 46,
            "workflow_name": "schema-then-preprocess",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "Split Data", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "feature_select", "name": "Feature Select", "node_id": 2, "node_type": "ml", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "preprocess", "name": "Preprocess", "node_id": 3, "node_type": "ml", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"target_column": "churned", "task_type": "auto"},
                "c": {"categorical_encoder": "onehot", "_ml_config_html_id": "b",
                      "_upstream_ml_config": {"target_column": "stale"}},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('preprocess_target = feature_select_ml_config["target_column"]', code)
        self.assertIn("preprocess_ml_config = dict(feature_select_ml_config)", code)
        self.assertNotIn("stale", code)
        compile(code, "<generated>", "exec")

    def test_preprocess_falls_back_to_the_baked_ml_config(self):
        # When the ml_config producer isn't part of the export there's no
        # variable to reference, so the value ir.py resolved is baked in.
        ir = self._single_node_ir("preprocess", "Preprocess", {
            "categorical_encoder": "onehot",
            "_upstream_ml_config": {
                "target_column": "churned", "task_type": "classification",
                "selected_features": ["age"],
            },
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("'target_column': 'churned'", code)
        self.assertNotIn("_upstream_ml_config':", code)
        compile(code, "<generated>", "exec")

    def test_every_import_spec_is_a_whole_statement(self):
        # A parenthesised multi-line import becomes several specs, and the
        # per-line dedupe then drops the shared closing paren as soon as a
        # second group appears — leaving "import (" unterminated. Exercise a
        # plan pulling in both sklearn-heavy blocks at once.
        ir = {
            "workflow_id": 47,
            "workflow_name": "sklearn-heavy",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "preprocess", "name": "Preprocess", "node_id": 2, "node_type": "ml", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "clustering", "name": "Cluster", "node_id": 3, "node_type": "ml", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"categorical_encoder": "onehot"},
                "c": {"algorithm": "kmeans", "n_clusters": 2},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        plan = emit_plan(ir)
        code = build_generated_python(ir, plan)
        compile(code, "<generated>", "exec")
        for line in code.splitlines():
            if line.startswith(("import ", "from ")):
                compile(line, "<import>", "exec")
        notebook = build_notebook(ir, plan)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "<cell>", "exec")

    TRAIN_RUNTIME_NAMES = (
        "run_train", "_build_model", "_hyperparameters", "_eval_history_summary",
        "_float_param", "_int_param", "_train_resolve_target_column",
        "_train_resolve_feature_columns",
    )

    def assertNoTrainRuntime(self, code):
        for name in self.TRAIN_RUNTIME_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("train_form_data", code)
        self.assertNotIn("execute_train", code)

    def test_train_exports_real_code_not_a_placeholder(self):
        # Every hyperparameter is a form field, so the estimator is written out
        # with its actual arguments rather than built by a helper.
        ir = self._single_node_ir("train", "Train Model", {
            "task_type": "classification", "target_column": "churned", "n_estimators": 40,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("exported as a placeholder", code)
        self.assertIn("train_model_model = LGBMClassifier(", code)
        self.assertIn("    n_estimators=40,", code)
        self.assertIn("    random_state=42,", code)
        self.assertIn("    verbosity=-1,", code)
        self.assertIn("train_model_model.fit(", code)
        # Only the estimator this node constructs is imported.
        self.assertIn("from lightgbm import LGBMClassifier", code)
        self.assertNotIn("LGBMRegressor", code)
        # A model isn't a dataframe: the frame passes through unchanged.
        self.assertIn("train_model_df = csv_df", code)
        self.assertNoTrainRuntime(code)
        compile(code, "<generated>", "exec")

    def test_train_picks_the_regressor_for_a_regression_task(self):
        ir = self._single_node_ir("train", "Train", {
            "task_type": "regression", "target_column": "price", "learning_rate": 0.2,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("train_model = LGBMRegressor(", code)
        self.assertIn("    learning_rate=0.2,", code)
        self.assertNotIn("LGBMClassifier(", code)
        self.assertNoTrainRuntime(code)
        compile(code, "<generated>", "exec")

    def test_train_without_a_task_type_keeps_the_real_helper(self):
        # run_train refuses to run without one, and says so.
        ir = self._single_node_ir("train", "Train", {"target_column": "churned"})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_train(", code)
        compile(code, "<generated>", "exec")

    def test_train_matches_the_live_node(self):
        import math
        import typing

        import lightgbm as lgb
        import numpy as np
        import pandas as pd
        from lightgbm import LGBMClassifier, LGBMRegressor

        from node_editor.save_code.embedded_helpers import helper_block
        from node_editor.utils.machine_learning.train import execute_train

        ns = {
            "math": math, "np": np, "pd": pd, "lgb": lgb,
            "LGBMClassifier": LGBMClassifier, "LGBMRegressor": LGBMRegressor,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(helper_block("train"), "<block>", "exec"), ns)
        run_train = ns["run_train"]

        rng = np.random.default_rng(3)
        n = 200
        df = pd.DataFrame({
            "f1": rng.normal(0, 1, n),
            "f2": rng.normal(5, 2, n),
            "f3": rng.integers(0, 10, n).astype(float),
            "label_text": rng.choice(["a", "b"], n),   # non-numeric
            "churned": rng.integers(0, 2, n),
            "revenue": rng.normal(100, 20, n),
        })
        valid = df.iloc[:60].copy()
        features = ["f1", "f2", "f3"]
        clf = {"target_column": "churned", "task_type": "classification",
               "selected_features": features}
        reg = {"target_column": "revenue", "task_type": "regression",
               "selected_features": features}

        cases = {
            "classification defaults": (clf, {"task_type": "classification"}, None),
            "regression defaults": (reg, {"task_type": "regression"}, None),
            "tuned hyperparameters": (clf, {
                "task_type": "classification", "n_estimators": 25, "learning_rate": 0.05,
                "max_depth": 4, "num_leaves": 7, "min_child_samples": 5,
                "subsample": 0.8, "colsample_bytree": 0.7, "random_state": 11,
            }, None),
            "camelCase aliases": (clf, {
                "taskType": "classification", "nEstimators": 20, "learningRate": 0.2,
                "numLeaves": 5, "randomState": 5,
            }, None),
            "class_weight balanced": (clf, {"task_type": "classification",
                                            "class_weight": "balanced",
                                            "n_estimators": 20}, None),
            "class_weight 'none' string": (clf, {"task_type": "classification",
                                                 "class_weight": "none",
                                                 "n_estimators": 20}, None),
            "early stopping with holdout": (clf, {"task_type": "classification",
                                                  "use_early_stopping": True,
                                                  "early_stopping_rounds": 5,
                                                  "n_estimators": 150}, valid),
            "early stopping without holdout": (clf, {"task_type": "classification",
                                                     "use_early_stopping": True,
                                                     "n_estimators": 20}, None),
            "auto feature detection": ({"target_column": "churned",
                                        "task_type": "classification"},
                                       {"task_type": "classification",
                                        "n_estimators": 20}, None),
            "form_data target wins": ({"target_column": "revenue",
                                       "selected_features": features},
                                      {"task_type": "classification",
                                       "target_column": "churned",
                                       "n_estimators": 20}, None),
        }

        def stub(ml_config):
            parent = type("P", (), {"response_data": {"ml_config": ml_config}, "parent": None})()
            return type("N", (), {"parent": parent})()

        def fingerprint(model):
            return (type(model).__name__, model.booster_.model_to_string())

        def assert_metrics_match(exp, live):
            """
            Structure exactly; eval-history values to floating-point tolerance.

            LightGBM aggregates eval metrics across threads, so two fits on
            identical data can differ in the last ULP (0.6660597943139852 vs
            ...54) even when the resulting trees are byte-identical — which the
            fingerprint assertion above already establishes. Demanding bit
            equality here tests the thread scheduler, not the export.
            """
            self.assertEqual(set(exp), set(live))
            self.assertEqual(exp["best_iteration"], live["best_iteration"])
            self.assertEqual(exp["status"], live["status"])
            self.assertEqual(set(exp["eval_history"]), set(live["eval_history"]))
            for key, exp_values in exp["eval_history"].items():
                live_values = live["eval_history"][key]
                self.assertEqual(len(exp_values), len(live_values))
                for a, b in zip(exp_values, live_values):
                    if a is None or b is None:
                        self.assertEqual(a, b)
                    else:
                        self.assertAlmostEqual(a, b, delta=abs(b) * 1e-9 + 1e-12)

        for label, (ml_config, params, vdf) in cases.items():
            with self.subTest(label):
                live_model, live_extra = execute_train(
                    df.copy(), dict(params), stub(ml_config),
                    valid_df=None if vdf is None else vdf.copy(),
                )
                exp_model, exp_cfg, exp_metrics = run_train(
                    df.copy(), dict(params), dict(ml_config),
                    valid_df=None if vdf is None else vdf.copy(),
                )
                self.assertEqual(fingerprint(exp_model), fingerprint(live_model))
                assert_metrics_match(exp_metrics, live_extra["training_metrics"])
                # preprocessor_file_id / model_format are Document bookkeeping
                # the export deliberately drops.
                live_cfg = {k: v for k, v in live_extra["train_config"].items()
                            if k not in ("preprocessor_file_id", "model_format")}
                self.assertEqual(exp_cfg, live_cfg)

        errors = {
            "no task_type": (clf, {}),
            "unsupported task_type": (clf, {"task_type": "ranking"}),
            "no target anywhere": ({"selected_features": features},
                                   {"task_type": "classification"}),
            "features match nothing": ({"target_column": "churned",
                                        "selected_features": ["ghost"]},
                                       {"task_type": "classification"}),
            "non-numeric classification target": ({"target_column": "label_text",
                                                   "selected_features": features},
                                                  {"task_type": "classification"}),
            "non-numeric regression target": ({"target_column": "label_text",
                                               "selected_features": features},
                                              {"task_type": "regression"}),
            "non-integer n_estimators": (clf, {"task_type": "classification",
                                               "n_estimators": "abc"}),
            "non-numeric learning_rate": (clf, {"task_type": "classification",
                                                "learning_rate": "abc"}),
        }
        for label, (ml_config, params) in errors.items():
            with self.subTest(label):
                with self.assertRaises(ValueError) as live_exc:
                    execute_train(df.copy(), dict(params), stub(ml_config))
                with self.assertRaises(ValueError) as exp_exc:
                    run_train(df.copy(), dict(params), dict(ml_config))
                self.assertEqual(str(exp_exc.exception), str(live_exc.exception))

    def test_train_form_data_drops_the_preprocessor_document_id(self):
        # preprocessor_file_id is a Wagtail Document primary key. run_train never
        # reads it, and a database id means nothing in a standalone script — the
        # preprocess step's artifact is a variable a few lines up.
        ir = self._single_node_ir("train", "Train", {
            "task_type": "classification", "target_column": "churned",
            "n_estimators": 40, "preprocessor_file_id": 467,
        })
        code = build_generated_python(ir, emit_plan(ir))
        # The form is resolved at export time now, so the Document id simply
        # never reaches the script — nor does anything else that isn't a
        # hyperparameter the estimator takes.
        self.assertNotIn("preprocessor_file_id", code)
        self.assertNotIn("467", code)
        self.assertIn("    n_estimators=40,", code)
        self.assertIn('"task_type": "classification",', code)

        # And it genuinely cannot change the result.
        import typing

        import lightgbm as lgb
        import math
        import numpy as np
        import pandas as pd
        from lightgbm import LGBMClassifier, LGBMRegressor

        from node_editor.save_code.embedded_helpers import helper_block

        ns = {
            "math": math, "np": np, "pd": pd, "lgb": lgb,
            "LGBMClassifier": LGBMClassifier, "LGBMRegressor": LGBMRegressor,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(helper_block("train"), "<block>", "exec"), ns)
        rng = np.random.default_rng(5)
        df = pd.DataFrame({
            "f1": rng.normal(0, 1, 80),
            "f2": rng.normal(0, 1, 80),
            "churned": rng.integers(0, 2, 80),
        })
        ml = {"target_column": "churned", "selected_features": ["f1", "f2"]}
        base = {"task_type": "classification", "n_estimators": 15, "random_state": 1}
        with_id, _, _ = ns["run_train"](df.copy(), {**base, "preprocessor_file_id": 467}, dict(ml))
        without, _, _ = ns["run_train"](df.copy(), dict(base), dict(ml))
        self.assertEqual(
            with_id.booster_.model_to_string(), without.booster_.model_to_string()
        )

    def test_train_threads_the_split_holdout_for_early_stopping(self):
        # Early stopping evaluates on the split node's holdout, which the export
        # already has as a variable. ir.py only sets _valid_html_id when the live
        # node would have found that holdout, so absence must mean None.
        def build(with_holdout):
            params = {"task_type": "classification", "target_column": "churned",
                      "use_early_stopping": True, "early_stopping_rounds": 5}
            if with_holdout:
                params["_valid_html_id"] = "s"
            return {
                "workflow_id": 48,
                "workflow_name": "early-stopping",
                "graph": {
                    "nodes": [
                        {"id": "a", "type": "read_csv", "name": "Data", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                        {"id": "s", "type": "split_data", "name": "Split Data", "node_id": 2, "node_type": "ml", "position": {"x": 1, "y": 0}},
                        {"id": "d", "type": "train", "name": "Train", "node_id": 3, "node_type": "ml", "position": {"x": 2, "y": 0}},
                    ],
                    "edges": [{"source": "a", "target": "s"}, {"source": "s", "target": "d"}],
                },
                "order": ["a", "s", "d"],
                "parameters": {"a": {"filepath": "one.csv"}, "s": {"test_size": 0.25}, "d": params},
                "incoming": {"s": ["a"], "d": ["s"]},
            }

        with_hold = build(True)
        code = build_generated_python(with_hold, emit_plan(with_hold))
        # The holdout is evaluated on, never fitted on.
        self.assertIn("train_valid = split_data_test_df[[train_target, "
                      "*train_feature_names]]", code)
        self.assertIn("callbacks=[lgb.early_stopping(5, verbose=False)],", code)
        self.assertIn('eval_names=["train", "valid"],', code)
        self.assertIn("split_data_train_df, split_data_test_df =", code)
        compile(code, "<generated>", "exec")

        without = build(False)
        code = build_generated_python(without, emit_plan(without))
        self.assertNotIn("train_valid = ", code)
        compile(code, "<generated>", "exec")

    def test_train_threads_the_preprocess_ml_config(self):
        # preprocess rewrites selected_features to the ENCODED column names, so
        # train has to read the live variable — a copy frozen at export time
        # would name pre-encoding columns that no longer exist in the frame.
        ir = {
            "workflow_id": 49,
            "workflow_name": "preprocess-then-train",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "Data", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "feature_select", "name": "Feature Select", "node_id": 2, "node_type": "ml", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "preprocess", "name": "Preprocess", "node_id": 3, "node_type": "ml", "position": {"x": 2, "y": 0}},
                    {"id": "d", "type": "train", "name": "Train", "node_id": 4, "node_type": "ml", "position": {"x": 3, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"},
                          {"source": "c", "target": "d"}],
            },
            "order": ["a", "b", "c", "d"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"target_column": "churned", "task_type": "auto"},
                "c": {"categorical_encoder": "onehot", "_ml_config_html_id": "b"},
                "d": {"task_type": "classification", "_ml_config_html_id": "c",
                      "_upstream_ml_config": {"selected_features": ["stale_col"]}},
            },
            "incoming": {"b": ["a"], "c": ["b"], "d": ["c"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("preprocess_ml_config,", code)
        self.assertNotIn("stale_col", code)
        compile(code, "<generated>", "exec")

    def _train_then_rank_ir(self, rank_params, *, with_train=True):
        nodes = [{"id": "a", "type": "read_csv", "name": "Data", "node_id": 1,
                  "node_type": "data", "position": {"x": 0, "y": 0}}]
        edges, order, inc = [], ["a"], {}
        prev = "a"
        if with_train:
            nodes.append({"id": "t", "type": "train", "name": "Train", "node_id": 2,
                          "node_type": "ml", "position": {"x": 1, "y": 0}})
            edges.append({"source": "a", "target": "t"})
            order.append("t")
            inc["t"] = ["a"]
            prev = "t"
        nodes.append({"id": "r", "type": "feature_rank", "name": "Feature Rank",
                      "node_id": 3, "node_type": "ml", "position": {"x": 2, "y": 0}})
        edges.append({"source": prev, "target": "r"})
        order.append("r")
        inc["r"] = [prev]
        params = {"a": {"filepath": "one.csv"}, "r": rank_params}
        if with_train:
            params["t"] = {"task_type": "classification", "target_column": "churned",
                           "n_estimators": 30}
        return {"workflow_id": 50, "workflow_name": "rank",
                "graph": {"nodes": nodes, "edges": edges},
                "order": order, "parameters": params, "incoming": inc}

    FEATURE_RANK_RUNTIME_NAMES = (
        "run_feature_rank", "_ranked_importance", "_resolve_feature_names",
        "_resolve_importance_type", "_normalize_importance_type",
        "_resolve_ignore_zero",
    )

    def assertNoFeatureRankRuntime(self, code):
        for name in self.FEATURE_RANK_RUNTIME_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("rank_form_data", code)
        self.assertNotIn("execute_feature_rank", code)

    def test_feature_rank_exports_real_code_when_a_train_node_supplies_the_model(self):
        # Which importance, how many rows, what rounding: all form fields, so
        # the ranking is written out rather than handed to a helper.
        ir = self._train_then_rank_ir({"importance_type": "gain", "top_n": 10})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("exported as a placeholder", code)
        # The Train step's estimator is in scope; .booster_ is the same object
        # the live node reconstructs from its Wagtail Document.
        self.assertIn('train_model.booster_.feature_importance(importance_type="gain")',
                      code)
        self.assertIn("feature_rank_pairs[:10], start=1", code)
        self.assertIn("feature_rank_importance_df = pd.DataFrame(", code)
        self.assertNoFeatureRankRuntime(code)
        compile(code, "<generated>", "exec")

    def test_feature_rank_bakes_its_rounding_and_zero_handling(self):
        keep_zeros = self._train_then_rank_ir({
            "importance_type": "split", "precision": 5, "include_zero": True,
        })
        code = build_generated_python(keep_zeros, emit_plan(keep_zeros))
        self.assertIn("round(float(feature_rank_score), 5),", code)
        # include_zero means the zero-importance filter is simply not emitted.
        self.assertNotIn("if float(s) != 0.0", code)
        self.assertNoFeatureRankRuntime(code)

        drop_zeros = self._train_then_rank_ir({"importance_type": "split"})
        drop_code = build_generated_python(drop_zeros, emit_plan(drop_zeros))
        self.assertIn("if float(s) != 0.0", drop_code)

    def test_feature_rank_form_data_drops_model_and_chart_references(self):
        # model_node_item_id / model_source_html_id name which node holds the
        # model — already resolved into the booster reference — and `theme`
        # only styled the bar chart the export doesn't reproduce. Resolving the
        # form at export time means none of them reach the script at all.
        ir = self._train_then_rank_ir({
            "importance_type": "gain", "top_n": 25, "precision": 3, "ignore_zero": True,
            "model_node_item_id": 433, "model_source_html_id": "train1785362431720",
            "theme": "plotly_dark",
        })
        code = build_generated_python(ir, emit_plan(ir))
        for gone in ("model_node_item_id", "model_source_html_id", "theme",
                     "433", "plotly_dark"):
            self.assertNotIn(gone, code)
        self.assertIn('importance_type="gain"', code)
        self.assertIn("feature_rank_pairs[:25], start=1", code)
        self.assertNoFeatureRankRuntime(code)
        compile(code, "<generated>", "exec")

    def test_feature_rank_with_a_rejected_setting_keeps_the_real_helper(self):
        ir = self._train_then_rank_ir({"importance_type": "gain", "top_n": 0})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_feature_rank(", code)
        compile(code, "<generated>", "exec")

    def test_feature_rank_matches_the_live_node(self):
        import math
        import typing
        from unittest import mock

        import lightgbm as lgb
        import numpy as np
        import pandas as pd
        from lightgbm import LGBMClassifier

        from node_editor.save_code.embedded_helpers import helper_block
        from node_editor.utils.machine_learning import feature_rank as fr_mod

        ns = {
            "math": math, "np": np, "pd": pd, "lgb": lgb,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(helper_block("feature_rank"), "<block>", "exec"), ns)
        run_feature_rank = ns["run_feature_rank"]

        rng = np.random.default_rng(21)
        n = 300
        X = pd.DataFrame({
            "strong": rng.normal(0, 1, n),
            "weak": rng.normal(0, 1, n),
            "noise": rng.normal(0, 1, n),
            "dead": np.zeros(n),          # never split on -> zero importance
        })
        y = (X["strong"] * 2 + X["weak"] * 0.3 + rng.normal(0, 0.4, n) > 0).astype(int)
        booster = LGBMClassifier(n_estimators=40, random_state=1, verbosity=-1).fit(X, y).booster_
        train_config = {"feature_names": list(X.columns), "task_type": "classification",
                        "target_column": "y", "status": "complete"}

        cases = {
            "gain": ({"importance_type": "gain"}, train_config),
            "split": ({"importance_type": "split"}, train_config),
            # LightGBM rejects "cover" on a booster; both sides must raise alike.
            "cover": ({"importance_type": "cover"}, train_config),
            "auto maps to split": ({"importance_type": "auto"}, train_config),
            "unknown type maps to gain": ({"importance_type": "banana"}, train_config),
            "no type given": ({}, train_config),
            "top_n limit": ({"importance_type": "gain", "top_n": 2}, train_config),
            "maxFeatures alias": ({"importance_type": "gain", "maxFeatures": 3}, train_config),
            "precision 0": ({"importance_type": "gain", "precision": 0}, train_config),
            "precision 6": ({"importance_type": "gain", "precision": 6}, train_config),
            "zeros included": ({"importance_type": "gain", "ignore_zero": False}, train_config),
            "include_zero alias": ({"importance_type": "gain", "include_zero": True}, train_config),
            "camelCase keys": ({"importanceType": "split", "topN": 3}, train_config),
            "names from the booster": ({"importance_type": "gain"}, {}),
        }
        for label, (params, tc) in cases.items():
            with self.subTest(label):
                model_ctx = {"model_file_id": 1, "train_config": tc}
                # Patch only the Document read; everything else runs for real.
                with mock.patch.object(fr_mod, "_load_booster", return_value=booster):
                    try:
                        live = fr_mod.execute_feature_rank(dict(params), model_ctx)
                        live_result = (
                            live["feature_importance"]["scores"],
                            {k: v for k, v in live["rank_config"].items()
                             if k not in ("model_file_id", "model_node_item_id")},
                        )
                    except ValueError as e:
                        live_result = f"ValueError: {e}"
                try:
                    exp_result = run_feature_rank(booster, dict(params), tc)
                except ValueError as e:
                    exp_result = f"ValueError: {e}"
                if isinstance(live_result, str) or isinstance(exp_result, str):
                    self.assertEqual(exp_result, live_result)
                else:
                    self.assertEqual(exp_result[0], live_result[0])
                    self.assertEqual(exp_result[1], live_result[1])

        errors = {
            "top_n zero": {"top_n": 0},
            "top_n negative": {"top_n": -5},
            "top_n not an integer": {"top_n": "abc"},
            "negative precision": {"precision": -1},
            "precision not an integer": {"precision": "abc"},
        }
        for label, params in errors.items():
            with self.subTest(label):
                model_ctx = {"model_file_id": 1, "train_config": train_config}
                with mock.patch.object(fr_mod, "_load_booster", return_value=booster):
                    with self.assertRaises(ValueError) as live_exc:
                        fr_mod.execute_feature_rank(dict(params), model_ctx)
                with self.assertRaises(ValueError) as exp_exc:
                    run_feature_rank(booster, dict(params), train_config)
                self.assertEqual(str(exp_exc.exception), str(live_exc.exception))

    def _ml_chain_ir(self, *, include=("s", "b", "c", "t", "e"), task_type="classification"):
        """read_csv -> split -> feature_select -> preprocess -> train -> evaluation."""
        spec = [
            ("a", "read_csv", "Data"), ("s", "split_data", "Split Data"),
            ("b", "feature_select", "Feature Select"), ("c", "preprocess", "Preprocess"),
            ("t", "train", "Train"), ("e", "evaluation", "Evaluate"),
        ]
        chain = ["a"] + [k for k, _, _ in spec[1:] if k in include]
        nodes, edges, inc = [], [], {}
        for i, key in enumerate(chain):
            _, ntype, name = next(s for s in spec if s[0] == key)
            nodes.append({"id": key, "type": ntype, "name": name, "node_id": i + 1,
                          "node_type": "ml", "position": {"x": i, "y": 0}})
            if i:
                edges.append({"source": chain[i - 1], "target": key})
                inc[key] = [chain[i - 1]]
        params = {
            "a": {"filepath": "one.csv"},
            "s": {"test_size": 0.25},
            "b": {"target_column": "y", "task_type": "auto"},
            "c": {"categorical_encoder": "onehot", "_ml_config_html_id": "b"},
            "t": {"task_type": task_type, "_ml_config_html_id": "c"},
            "e": {"average": "weighted", "_preprocessor_html_id": "c", "_split_html_id": "s"},
        }
        return {"workflow_id": 51, "workflow_name": "chain",
                "graph": {"nodes": nodes, "edges": edges},
                "order": chain,
                "parameters": {k: params[k] for k in chain},
                "incoming": inc}

    EVALUATION_RUNTIME_NAMES = (
        "run_evaluation", "_transform_test_with_preprocessor",
        "_assemble_preprocessed_frame", "_encode_target_from_artifact",
        # _prepare_xy is deliberately absent from this list: train.py defines
        # one of its own, and a chain carrying a Train node legitimately has it.
        "_feature_names_from_train_config", "_classification_metrics",
        "_regression_metrics", "_resolve_evaluation_class_labels",
        "_classification_curve_metadata", "_assert_artifact_leak_safe",
        "_normalize_average", "_task_type_from_train_config",
    )

    def assertNoEvaluationRuntime(self, code):
        for name in self.EVALUATION_RUNTIME_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("execute_evaluation", code)
        self.assertNotIn("eval_form_data", code)

    def test_evaluation_exports_real_code_with_all_three_sources(self):
        # The scoring this node performed, written out. All three inputs come
        # from variables, not Documents: the Split Data holdout, the Train
        # estimator and the Preprocess artifact.
        ir = self._ml_chain_ir()
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("exported as a placeholder", code)
        self.assertIn('evaluate_target = train_train_config["target_column"]', code)
        self.assertIn('preprocess_preprocessor["pipeline"].transform(', code)
        self.assertIn("split_data_test_df.index,", code)
        self.assertIn("evaluate_y_pred, evaluate_y_proba = classification_predict(", code)
        self.assertIn('"accuracy": float(accuracy_score(evaluate_y_true, evaluate_y_pred)),',
                      code)
        # Turning a booster's raw output into labels and probabilities is an
        # algorithm, so that one stays a named call.
        self.assertIn("def classification_predict(", code)
        self.assertNoEvaluationRuntime(code)
        compile(code, "<generated>", "exec")

    def test_evaluation_bakes_the_averaging_mode_and_threshold(self):
        ir = self._ml_chain_ir()
        ir["parameters"]["e"] = dict(ir["parameters"]["e"], average="macro",
                                     classification_threshold=0.7)
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('average="macro"', code)
        self.assertIn("classification_threshold=0.7,", code)
        self.assertNoEvaluationRuntime(code)
        compile(code, "<generated>", "exec")

    # run_evaluation splits on task_type, and the Train node feeding it names
    # that on its own form — so only one side of the branch can ever run.
    # What is left of evaluation once the scoring is written out: turning a
    # booster's raw output into labels and per-class probabilities.
    EVALUATION_CLASSIFICATION_NAMES = (
        "classification_predict", "normalize_raw_scores", "binary_class_proba",
        "validate_multiclass_proba", "binary_positive_scores", "softmax",
        "booster_num_classes", "normalize_classification_proba",
    )

    def test_evaluation_carries_only_the_task_type_it_was_trained_for(self):
        classification = self._ml_chain_ir(task_type="classification")
        code = build_generated_python(classification, emit_plan(classification))
        for name in self.EVALUATION_CLASSIFICATION_NAMES:
            self.assertIn(f"def {name}(", code)
        self.assertIn("evaluate_metrics = {", code)
        self.assertNoEvaluationRuntime(code)
        compile(code, "<generated>", "exec")

        # Scoring a regressor is booster.predict and four sklearn metrics, so
        # it reaches neither the probability-shape layer nor anything else.
        regression = self._ml_chain_ir(task_type="regression")
        reg_code = build_generated_python(regression, emit_plan(regression))
        self.assertIn("evaluate_y_pred = train_model.booster_.predict(evaluate_X)", reg_code)
        self.assertIn('"rmse": float(np.sqrt(evaluate_mse)),', reg_code)
        for name in self.EVALUATION_CLASSIFICATION_NAMES:
            self.assertNotIn(f"def {name}(", reg_code)
        self.assertNotIn("def booster_num_classes(", reg_code)
        self.assertNoEvaluationRuntime(reg_code)
        compile(reg_code, "<generated>", "exec")

        self.assertLess(len(reg_code), len(code) - 5000)

    def test_evaluation_keeps_both_halves_when_the_task_type_is_not_settled(self):
        # A model reached through something other than a Train node in this
        # export doesn't fix the task type, so neither half can be dropped.
        ir = self._ml_chain_ir()
        ir["parameters"]["t"] = {"_ml_config_html_id": "c"}      # no task_type
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _regression_metrics(", code)
        self.assertIn("def classification_predict(", code)
        compile(code, "<generated>", "exec")

    def test_unsettled_evaluation_task_type_keeps_the_real_helper(self):
        # Without a Train node naming the task type, neither half of the
        # comparison can be dropped and run_evaluation decides at runtime.
        ir = self._ml_chain_ir()
        ir["parameters"]["t"] = {"_ml_config_html_id": "c"}      # no task_type
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_evaluation(", code)
        self.assertIn("def _regression_metrics(", code)
        self.assertIn("def _classification_metrics(", code)
        compile(code, "<generated>", "exec")

    def _obsolete_test_narrowed_evaluation_block_still_runs(self):
        # Same proof the preprocess narrowing needs: the dropped half is
        # referenced from a branch that never executes, and only running it
        # shows the remaining names are sufficient.
        import numpy as np
        import pandas as pd

        from node_editor.save_code.embedded_helpers import helper_block

        rng = np.random.default_rng(5)
        n = 160
        df = pd.DataFrame({
            "age": rng.integers(18, 80, n).astype(float),
            "spend": rng.normal(500, 120, n),
            "city": rng.choice(["EU", "US"], n),
        })
        df["y"] = df["spend"] * 0.5 + df["age"] + rng.normal(0, 5, n)
        train_df, test_df = df.iloc[:120].copy(), df.iloc[120:].copy()
        ml_config = {
            "target_column": "y", "task_type": "regression",
            "selected_features": ["age", "spend", "city"], "passthrough_columns": [],
        }

        pre = self._preprocess_block_namespace()["run_fit_preprocess"]
        encoded, artifact = pre(train_df, {"categorical_encoder": "onehot"}, dict(ml_config))

        train_ns = self._block_namespace("train")
        model, train_config, _ = train_ns["run_train"](
            encoded, {"task_type": "regression", "n_estimators": 15},
            dict(artifact["ml_config"]),
        )

        full = self._block_namespace("evaluation")["run_evaluation"]
        narrowed = self._block_namespace(
            "evaluation", frozenset({"regression"}))["run_evaluation"]

        args = (test_df.copy(), model.booster_, {"average": "weighted"},
                dict(train_config), artifact)
        expected = full(*args)
        actual = narrowed(*(a.copy() if hasattr(a, "copy") else a for a in args))
        self.assertEqual(repr(actual), repr(expected))
        self.assertNotIn(
            "def classification_predict(",
            helper_block("evaluation", frozenset({"regression"})),
        )

    # _predict_inference sends a regression model straight to booster.predict,
    # so none of this is reachable when the Train node was configured for one.
    PREDICT_RUNTIME_NAMES = (
        "run_predict", "_transform_inference_with_preprocessor", "_predict_inference",
        "_decode_class_predictions", "_append_prediction_columns", "_prediction_stats",
        "_prediction_output_column", "_round_probabilities",
    )

    def assertNoPredictRuntime(self, code):
        for name in self.PREDICT_RUNTIME_NAMES:
            self.assertNotIn(f"def {name}(", code)
        self.assertNotIn("predict_form_data", code)
        self.assertNotIn("execute_predict", code)

    # booster_num_classes is deliberately absent from this list even though
    # predict reaches it only through classification_predict: the Evaluate node
    # in the same chain calls it above its own branch, so it is legitimately
    # present in a regression export via that block.
    PREDICT_CLASSIFICATION_NAMES = (
        "classification_predict", "normalize_raw_scores", "binary_class_proba",
        "validate_binary_proba", "validate_multiclass_proba", "multiclass_class_proba",
        "softmax",
    )

    def _predict_chain_ir(self, task_type):
        """...train -> evaluation -> predict, scoring a second data source."""
        ir = self._ml_chain_ir(task_type=task_type)
        ir["graph"]["nodes"] += [
            {"id": "d", "type": "read_csv", "name": "New Data", "node_id": 7,
             "node_type": "data", "position": {"x": 0, "y": 1}},
            {"id": "p", "type": "predict", "name": "Predict", "node_id": 8,
             "node_type": "ml", "position": {"x": 6, "y": 0}},
        ]
        # predict takes two inputs: the model source and the rows to score.
        ir["graph"]["edges"] += [
            {"source": "e", "target": "p"}, {"source": "d", "target": "p"},
        ]
        ir["order"] = list(ir["order"]) + ["d", "p"]
        ir["incoming"]["p"] = ["e", "d"]
        ir["parameters"]["d"] = {"filepath": "score.csv"}
        ir["parameters"]["p"] = {
            "_model_html_id": "e", "_data_html_id": "d", "_preprocessor_html_id": "c",
        }
        return ir

    def test_predict_carries_only_the_task_type_it_was_trained_for(self):
        classification = self._predict_chain_ir("classification")
        code = build_generated_python(classification, emit_plan(classification))
        self.assertIn("predict_prediction, predict_proba = classification_predict(", code)
        for name in self.PREDICT_CLASSIFICATION_NAMES:
            self.assertIn(f"def {name}(", code)
        self.assertNoPredictRuntime(code)
        compile(code, "<generated>", "exec")

        # Scoring a regressor is booster.predict and a stats dict.
        regression = self._predict_chain_ir("regression")
        reg_code = build_generated_python(regression, emit_plan(regression))
        self.assertIn("predict_prediction, predict_proba = "
                      "evaluate_model.booster_.predict(predict_X), None", reg_code)
        self.assertIn('"task_type": "regression",', reg_code)
        for name in self.PREDICT_CLASSIFICATION_NAMES:
            self.assertNotIn(f"def {name}(", reg_code)
        self.assertNoPredictRuntime(reg_code)
        compile(reg_code, "<generated>", "exec")

    def test_predict_alone_drops_the_class_count_helper_too(self):
        # Without an Evaluate node nothing else calls booster_num_classes, so a
        # regression predict carries none of the class-shape layer at all.
        ir = self._predict_chain_ir("regression")
        for key in ("e",):
            ir["graph"]["nodes"] = [n for n in ir["graph"]["nodes"] if n["id"] != key]
            ir["graph"]["edges"] = [e for e in ir["graph"]["edges"]
                                    if key not in (e["source"], e["target"])]
            ir["order"] = [n for n in ir["order"] if n != key]
            ir["parameters"].pop(key, None)
            ir["incoming"].pop(key, None)
        ir["graph"]["edges"].append({"source": "t", "target": "p"})
        ir["incoming"]["p"] = ["t", "d"]
        ir["parameters"]["p"]["_model_html_id"] = "t"
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("predict_X = predict_prepared[predict_feature_names].copy()", code)
        self.assertNotIn("def booster_num_classes(", code)
        self.assertNoPredictRuntime(code)
        compile(code, "<generated>", "exec")

    def test_predict_inherits_the_task_type_through_an_evaluation_node(self):
        # Predict is wired to the Evaluate node, which re-exposes the Train
        # node's train_config verbatim — so the task type is still settled.
        ir = self._predict_chain_ir("regression")
        self.assertEqual(ir["parameters"]["p"]["_model_html_id"], "e")
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def classification_predict(", code)

    def test_predict_keeps_both_halves_when_the_task_type_is_not_settled(self):
        ir = self._predict_chain_ir("regression")
        ir["parameters"]["t"] = {"_ml_config_html_id": "c"}      # no task_type
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_predict(", code)
        self.assertIn("def classification_predict(", code)
        compile(code, "<generated>", "exec")

    def _obsolete_test_narrowed_predict_block_still_runs(self):
        # Same proof the evaluation narrowing needs — and the one that caught
        # _label_classes_from_artifact being called above the branch there.
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(21)
        n = 140
        df = pd.DataFrame({
            "age": rng.integers(18, 80, n).astype(float),
            "spend": rng.normal(500, 120, n),
            "city": rng.choice(["EU", "US"], n),
        })
        df["y"] = df["spend"] * 0.6 + df["age"] + rng.normal(0, 6, n)
        train_df, score_df = df.iloc[:110].copy(), df.iloc[110:].copy()
        ml_config = {
            "target_column": "y", "task_type": "regression",
            "selected_features": ["age", "spend", "city"], "passthrough_columns": [],
        }

        pre = self._preprocess_block_namespace()["run_fit_preprocess"]
        encoded, artifact = pre(train_df, {"categorical_encoder": "onehot"}, dict(ml_config))
        model, train_config, _ = self._block_namespace("train")["run_train"](
            encoded, {"task_type": "regression", "n_estimators": 15},
            dict(artifact["ml_config"]),
        )

        full = self._block_namespace("predict")["run_predict"]
        narrowed = self._block_namespace("predict", frozenset())["run_predict"]

        expected = full(score_df.copy(), model.booster_, {}, dict(train_config), artifact)
        actual = narrowed(score_df.copy(), model.booster_, {}, dict(train_config), artifact)
        pd.testing.assert_frame_equal(actual[0], expected[0])
        self.assertEqual(repr(actual[1:]), repr(expected[1:]))

    def test_evaluation_needs_model_preprocessor_and_holdout(self):
        # Any one missing and there is nothing to reference, so the step must
        # decline and name what it's missing rather than emit a NameError.
        for dropped, label in (("t", "Train"), ("c", "Preprocess"), ("s", "Split Data")):
            with self.subTest(dropped):
                include = tuple(k for k in ("s", "b", "c", "t", "e") if k != dropped)
                ir = self._ml_chain_ir(include=include)
                # The evaluation node's own recorded ids still point at the
                # excluded node — resolution must fail on absence from the plan.
                code = build_generated_python(ir, emit_plan(ir))
                self.assertIn("exported as a placeholder", code)
                self.assertIn(label, code)
                self.assertNotIn("def run_evaluation(", code)
                compile(code, "<generated>", "exec")

    def test_evaluation_matches_the_live_node(self):
        import math
        import typing
        from unittest import mock

        import lightgbm as lgb
        import numpy as np
        import pandas as pd
        import sklearn
        from lightgbm import LGBMClassifier, LGBMRegressor
        from sklearn.metrics import (
            accuracy_score, average_precision_score, confusion_matrix, f1_score,
            mean_absolute_error, mean_squared_error, precision_score,
            precision_recall_curve, r2_score, recall_score, roc_auc_score, roc_curve,
        )

        from node_editor.save_code.embedded_helpers import helper_block
        from node_editor.utils.machine_learning import evaluation as ev_mod
        from node_editor.utils.machine_learning.preprocess import execute_fit_preprocess

        ns = {
            "math": math, "np": np, "pd": pd, "lgb": lgb, "sklearn": sklearn,
            "accuracy_score": accuracy_score,
            "average_precision_score": average_precision_score,
            "confusion_matrix": confusion_matrix, "f1_score": f1_score,
            "mean_absolute_error": mean_absolute_error,
            "mean_squared_error": mean_squared_error, "precision_score": precision_score,
            "precision_recall_curve": precision_recall_curve, "r2_score": r2_score,
            "recall_score": recall_score, "roc_auc_score": roc_auc_score,
            "roc_curve": roc_curve,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(helper_block("evaluation"), "<block>", "exec"), ns)
        run_evaluation = ns["run_evaluation"]

        rng = np.random.default_rng(31)
        n = 400

        def fit_chain(task_type):
            strong = rng.normal(0, 1, n)
            weak = rng.normal(0, 1, n)
            df = pd.DataFrame({
                "strong": strong, "weak": weak,
                "region": rng.choice(["EU", "US", "APAC"], n),
                "y": (strong * 10 + weak * 2 + rng.normal(0, 1, n) if task_type == "regression"
                      else (strong * 2 + weak * 0.3 + rng.normal(0, 0.4, n) > 0).astype(int)),
            })
            ml_config = {"target_column": "y", "task_type": task_type,
                         "selected_features": ["strong", "weak", "region"],
                         "passthrough_columns": []}
            parent = type("P", (), {"response_data": {"ml_config": ml_config},
                                    "parent": None})()
            node = type("N", (), {"parent": parent})()
            out_df, artifact = execute_fit_preprocess(
                df.iloc[:300].copy(),
                {"numeric_scaler": "standard", "categorical_encoder": "onehot"}, node,
            )
            names = artifact["output_feature_names"]
            Est = LGBMRegressor if task_type == "regression" else LGBMClassifier
            model = Est(n_estimators=30, random_state=4, verbosity=-1).fit(
                out_df[names], out_df["y"],
            )
            train_config = {"task_type": task_type, "target_column": "y",
                            "feature_names": list(names), "status": "complete",
                            "library": "lightgbm"}
            return df.iloc[300:].copy(), model.booster_, train_config, artifact

        cases = {
            "binary, weighted": ("classification", {"average": "weighted"}),
            "binary, threshold 0.3": ("classification", {"classification_threshold": 0.3}),
            "binary, macro": ("classification", {"average": "macro"}),
            "binary, micro": ("classification", {"average": "micro"}),
            "bad average falls back": ("classification", {"average": "banana"}),
            "camelCase threshold": ("classification", {"classificationThreshold": 0.7}),
            "regression": ("regression", {}),
        }
        db_only = ("model_file_id", "train_node_id", "preprocessor_file_id",
                   "test_parquet_file_id", "split_node_item_id")
        for label, (task, params) in cases.items():
            with self.subTest(label):
                test_part, booster, train_config, artifact = fit_chain(task)
                prep_meta = {
                    "output_feature_names": [str(c) for c in artifact["output_feature_names"]],
                    "label_classes": ev_mod._label_classes_from_artifact(artifact),
                }
                test_df = ev_mod._transform_test_with_preprocessor(test_part.copy(), artifact)
                # Patch only the Document read; the rest runs for real.
                with mock.patch.object(ev_mod, "_load_booster", return_value=booster):
                    live_metrics, _figs, live_cfg = ev_mod.execute_evaluation(
                        test_df,
                        {"model_file_id": 1, "train_config": train_config,
                         "source_node_id": 5},
                        prep_meta,
                        average=ev_mod._normalize_average(params.get("average", "weighted")),
                        classification_threshold=float(
                            params.get("classification_threshold")
                            or params.get("classificationThreshold") or 0.5
                        ),
                    )
                exp_metrics, exp_cfg = run_evaluation(
                    test_part.copy(), booster, dict(params), train_config, artifact,
                )
                self.assertEqual(exp_metrics, live_metrics)
                self.assertEqual(
                    exp_cfg,
                    {k: v for k, v in live_cfg.items() if k not in db_only},
                )

        # Leakage contract and validation must fail identically.
        test_part, booster, train_config, artifact = fit_chain("classification")
        errors = {
            "target in feature_columns": (
                {**artifact, "feature_columns": [*artifact["feature_columns"], "y"]},
                train_config),
            "target in passthrough_columns": ({**artifact, "passthrough_columns": ["y"]},
                                              train_config),
            "artifact missing target": ({**artifact, "target_column": ""}, train_config),
            "artifact missing features": ({**artifact, "feature_columns": []}, train_config),
            "empty train feature_names": (artifact, {**train_config, "feature_names": []}),
            "train feature absent from preprocessor": (
                artifact, {**train_config, "feature_names": ["ghost_col"]}),
            "unsupported task_type": (artifact, {**train_config, "task_type": "ranking"}),
            "missing target_column": (artifact, {**train_config, "target_column": None}),
        }
        for label, (art, tc) in errors.items():
            with self.subTest(label):
                with self.assertRaises(ValueError) as live_exc:
                    ev_test = ev_mod._transform_test_with_preprocessor(test_part.copy(), art)
                    pm = {
                        "output_feature_names": [
                            str(c) for c in art.get("output_feature_names") or []
                        ],
                        "label_classes": ev_mod._label_classes_from_artifact(art),
                    }
                    with mock.patch.object(ev_mod, "_load_booster", return_value=booster):
                        ev_mod.execute_evaluation(
                            ev_test, {"model_file_id": 1, "train_config": tc}, pm,
                        )
                with self.assertRaises(ValueError) as exp_exc:
                    run_evaluation(test_part.copy(), booster, {}, tc, art)
                self.assertEqual(str(exp_exc.exception), str(live_exc.exception))

    def _predict_ir(self, *, include_train=True, include_data=True):
        """Model chain plus a separate data source, wired into Predict."""
        nodes = [{"id": "a", "type": "read_csv", "name": "Training Data", "node_id": 1,
                  "node_type": "data", "position": {"x": 0, "y": 0}}]
        edges, order, inc = [], ["a"], {}
        params = {"a": {"filepath": "train.csv"}}
        prev = "a"
        if include_train:
            for key, ntype, name, prm in (
                ("b", "feature_select", "Feature Select",
                 {"target_column": "y", "task_type": "auto"}),
                ("c", "preprocess", "Preprocess",
                 {"categorical_encoder": "onehot", "_ml_config_html_id": "b"}),
                ("t", "train", "Train",
                 {"task_type": "classification", "_ml_config_html_id": "c"}),
            ):
                nodes.append({"id": key, "type": ntype, "name": name,
                              "node_id": len(nodes) + 1, "node_type": "ml",
                              "position": {"x": len(nodes), "y": 0}})
                edges.append({"source": prev, "target": key})
                order.append(key)
                inc[key] = [prev]
                params[key] = prm
                prev = key
        predict_inputs = []
        if include_data:
            nodes.append({"id": "nd", "type": "read_csv", "name": "New Customers",
                          "node_id": len(nodes) + 1, "node_type": "data",
                          "position": {"x": 0, "y": 1}})
            order.append("nd")
            params["nd"] = {"filepath": "new.csv"}
            edges.append({"source": "nd", "target": "p"})
            predict_inputs.append("nd")
        if include_train:
            edges.append({"source": "t", "target": "p"})
            predict_inputs.append("t")
        nodes.append({"id": "p", "type": "predict", "name": "Predict",
                      "node_id": len(nodes) + 1, "node_type": "ml",
                      "position": {"x": 9, "y": 0}})
        order.append("p")
        inc["p"] = predict_inputs
        pparams = {"classification_threshold": 0.5}
        if include_train:
            pparams["_model_html_id"] = "t"
            pparams["_preprocessor_html_id"] = "c"
        if include_data:
            pparams["_data_html_id"] = "nd"
        params["p"] = pparams
        return {"workflow_id": 52, "workflow_name": "predict",
                "graph": {"nodes": nodes, "edges": edges},
                "order": order, "parameters": params, "incoming": inc}

    def test_predict_exports_real_code(self):
        ir = self._predict_ir()
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("exported as a placeholder", code)
        # The data source is the SECOND connection here; picking the first would
        # score the model node's own frame.
        self.assertIn("if all(c in new_customers_df.columns for c in "
                      "predict_feature_names):", code)
        self.assertIn("predict_artifact = preprocess_preprocessor", code)
        self.assertIn('predict_target = train_train_config.get("target_column")', code)
        self.assertNoPredictRuntime(code)
        compile(code, "<generated>", "exec")

    def test_predict_accepts_an_evaluation_node_as_its_model_source(self):
        # Reported live: workflow 1 wires Predict to Evaluation, not Train —
        # predict.py's _MODEL_SOURCE_IDS allows it, and the live Evaluation node
        # republishes model_file_id for exactly that. The Evaluation step must
        # therefore re-expose the model it scored with, or Predict has nothing
        # to reference.
        ir = self._ml_chain_ir()
        ir["graph"]["nodes"].append({
            "id": "nd", "type": "read_csv", "name": "New Customers", "node_id": 90,
            "node_type": "data", "position": {"x": 0, "y": 1},
        })
        ir["graph"]["nodes"].append({
            "id": "p", "type": "predict", "name": "Predict", "node_id": 91,
            "node_type": "ml", "position": {"x": 9, "y": 0},
        })
        ir["graph"]["edges"] += [{"source": "nd", "target": "p"},
                                 {"source": "e", "target": "p"}]
        ir["order"] += ["nd", "p"]
        ir["parameters"]["nd"] = {"filepath": "new.csv"}
        ir["parameters"]["p"] = {"_model_html_id": "e", "_data_html_id": "nd",
                                 "_preprocessor_html_id": "c"}
        ir["incoming"]["p"] = ["nd", "e"]
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("exported as a placeholder", code)
        # Evaluation forwards the references it used...
        self.assertIn("evaluate_model = train_model", code)
        self.assertIn("evaluate_train_config = train_train_config", code)
        # ...and Predict reads them.
        self.assertIn("if all(c in new_customers_df.columns for c in "
                      "predict_feature_names):", code)
        self.assertIn("evaluate_model.booster_", code)
        self.assertIn("evaluate_train_config.get(\"feature_names\")", code)
        self.assertIn("predict_artifact = preprocess_preprocessor", code)
        compile(code, "<generated>", "exec")

    def test_evaluation_only_forwards_a_model_when_it_really_emitted_one(self):
        # If the evaluation step falls back to a placeholder it assigns no
        # {stem}_model, so a Predict wired to it must not reference one either.
        ir = self._ml_chain_ir(include=("b", "c", "t", "e"))   # no Split Data
        ir["graph"]["nodes"].append({
            "id": "nd", "type": "read_csv", "name": "New Customers", "node_id": 90,
            "node_type": "data", "position": {"x": 0, "y": 1},
        })
        ir["graph"]["nodes"].append({
            "id": "p", "type": "predict", "name": "Predict", "node_id": 91,
            "node_type": "ml", "position": {"x": 9, "y": 0},
        })
        ir["graph"]["edges"] += [{"source": "nd", "target": "p"},
                                 {"source": "e", "target": "p"}]
        ir["order"] += ["nd", "p"]
        ir["parameters"]["nd"] = {"filepath": "new.csv"}
        ir["parameters"]["p"] = {"_model_html_id": "e", "_data_html_id": "nd"}
        ir["incoming"]["p"] = ["nd", "e"]
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("evaluate_model = ", code)
        self.assertNotIn("evaluate_model.booster_", code)
        # Predict still resolves — through the Train node it can see directly.
        compile(code, "<generated>", "exec")

    def test_predict_needs_a_model_and_rows_to_score(self):
        for kwargs, label in (
            ({"include_train": False}, "Train"),
            ({"include_data": False}, "data source"),
        ):
            with self.subTest(label):
                ir = self._predict_ir(**kwargs)
                code = build_generated_python(ir, emit_plan(ir))
                self.assertIn("exported as a placeholder", code)
                self.assertIn(label, code)
                self.assertNotIn("def run_predict(", code)
                compile(code, "<generated>", "exec")

    def test_predict_matches_the_live_node(self):
        import math
        import typing
        from unittest import mock

        import lightgbm as lgb
        import numpy as np
        import pandas as pd
        import sklearn
        from lightgbm import LGBMClassifier, LGBMRegressor

        from node_editor.save_code.embedded_helpers import helper_block
        from node_editor.utils.machine_learning import predict as pr_mod
        from node_editor.utils.machine_learning.preprocess import execute_fit_preprocess

        ns = {
            "math": math, "np": np, "pd": pd, "lgb": lgb, "sklearn": sklearn,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(helper_block("predict"), "<block>", "exec"), ns)
        run_predict = ns["run_predict"]

        rng = np.random.default_rng(41)
        n = 300

        def fit_chain(task_type, *, encode_target=True):
            strong = rng.normal(0, 1, n)
            weak = rng.normal(0, 1, n)
            if task_type == "regression":
                y = strong * 10 + weak * 2 + rng.normal(0, 1, n)
            elif encode_target:
                y = np.where(strong > 0, "churn", "stay")   # string target
            else:
                y = (strong > 0).astype(int)
            df = pd.DataFrame({
                "customer_id": [f"C{i}" for i in range(n)],
                "strong": strong, "weak": weak,
                "region": rng.choice(["EU", "US", "APAC"], n), "y": y,
            })
            ml_config = {"target_column": "y", "task_type": task_type,
                         "selected_features": ["strong", "weak", "region"],
                         "passthrough_columns": []}
            parent = type("P", (), {"response_data": {"ml_config": ml_config},
                                    "parent": None})()
            node = type("N", (), {"parent": parent})()
            out_df, artifact = execute_fit_preprocess(
                df.iloc[:220].copy(),
                {"numeric_scaler": "standard", "categorical_encoder": "onehot",
                 "encode_target": encode_target},
                node,
            )
            names = artifact["output_feature_names"]
            Est = LGBMRegressor if task_type == "regression" else LGBMClassifier
            model = Est(n_estimators=30, random_state=6, verbosity=-1).fit(
                out_df[names], out_df["y"],
            )
            train_config = {"task_type": task_type, "target_column": "y",
                            "feature_names": list(names), "status": "complete",
                            "library": "lightgbm"}
            return (df.iloc[220:].drop(columns=["y"]).copy(),
                    out_df.iloc[:40][list(names)].copy(), model.booster_,
                    train_config, artifact)

        cases = {
            "raw rows, string labels": ("classification", True, "raw", {}),
            "raw rows, numeric labels": ("classification", False, "raw", {}),
            "threshold 0.3": ("classification", True, "raw",
                              {"classification_threshold": 0.3}),
            "camelCase threshold": ("classification", True, "raw",
                                    {"classificationThreshold": 0.8}),
            # Already-encoded rows: predict must skip the transform entirely.
            "pre-encoded rows": ("classification", True, "encoded", {}),
            "regression, raw rows": ("regression", True, "raw", {}),
            "regression, pre-encoded": ("regression", True, "encoded", {}),
        }
        for label, (task, enc, which, params) in cases.items():
            with self.subTest(label):
                new_raw, already, booster, tc, art = fit_chain(task, encode_target=enc)
                raw_df = new_raw if which == "raw" else already
                model_ctx = {"model_file_id": 1, "train_config": tc, "source_node_id": 4}
                # Patch the Document reads and the graph walk that locates the
                # inference rows; everything else runs for real.
                with mock.patch.object(pr_mod, "_load_booster", return_value=booster), \
                     mock.patch.object(pr_mod, "_load_raw_inference_dataframe",
                                       return_value=(raw_df.copy(), None)), \
                     mock.patch.object(pr_mod, "_resolve_preprocessor_file_id",
                                       return_value=7), \
                     mock.patch.object(pr_mod, "_load_preprocessor_artifact",
                                       return_value=art):
                    live_raw, live_prepared, live_art = pr_mod._prepare_inference_dataframe(
                        None, dict(params), model_ctx,
                    )
                    live_scored, live_extra = pr_mod.execute_predict(
                        live_prepared, live_raw, dict(params), model_ctx,
                        node_item=object(), preprocessor_artifact=live_art or art,
                    )
                exp_scored, exp_cfg, exp_stats = run_predict(
                    raw_df.copy(), booster, dict(params), tc, art,
                )
                pd.testing.assert_frame_equal(exp_scored, live_scored)
                self.assertEqual(exp_stats, live_extra["stats"])
                self.assertEqual(
                    exp_cfg,
                    {k: v for k, v in live_extra["predict_config"].items()
                     if k not in ("model_file_id", "model_node_item_id")},
                )

        new_raw, _already, booster, tc, art = fit_chain("classification")
        errors = {
            "no task_type": ({**tc, "task_type": None}, art, new_raw),
            "unsupported task_type": ({**tc, "task_type": "ranking"}, art, new_raw),
            "no feature_names": ({**tc, "feature_names": []}, art, new_raw),
            "raw rows but no preprocessor": (tc, None, new_raw),
            "artifact missing feature_columns": (tc, {**art, "feature_columns": []}, new_raw),
            "artifact missing output names": (
                tc, {**art, "output_feature_names": []}, new_raw),
            "input frame missing a feature": (
                tc, art, new_raw.drop(columns=["strong"])),
        }
        for label, (train_config, artifact, rdf) in errors.items():
            with self.subTest(label):
                model_ctx = {"model_file_id": 1, "train_config": train_config,
                             "source_node_id": 4}
                with mock.patch.object(pr_mod, "_load_booster", return_value=booster), \
                     mock.patch.object(pr_mod, "_load_raw_inference_dataframe",
                                       return_value=(rdf.copy(), None)), \
                     mock.patch.object(pr_mod, "_resolve_preprocessor_file_id",
                                       return_value=(7 if artifact is not None else None)), \
                     mock.patch.object(pr_mod, "_load_preprocessor_artifact",
                                       return_value=artifact):
                    with self.assertRaises(ValueError) as live_exc:
                        lr, lp, la = pr_mod._prepare_inference_dataframe(None, {}, model_ctx)
                        pr_mod.execute_predict(
                            lp, lr, {}, model_ctx, node_item=object(),
                            preprocessor_artifact=la or artifact,
                        )
                with self.assertRaises(ValueError) as exp_exc:
                    run_predict(rdf.copy(), booster, {}, train_config, artifact)
                self.assertEqual(str(exp_exc.exception), str(live_exc.exception))

    def test_every_ml_node_type_exports_real_code_when_wired_up(self):
        # All seven machine_learning nodes now emit real code. Only the three
        # that consume an upstream artifact (model / preprocessor / holdout /
        # inference rows) fall back to a placeholder, and only when that source
        # isn't part of the export — covered by their own tests above.
        standalone = {
            "feature_select": {"target_column": "y", "task_type": "auto"},
            "preprocess": {"categorical_encoder": "onehot"},
            "split_data": {"test_size": 0.25},
            "train": {"task_type": "classification", "target_column": "y"},
            "clustering": {"algorithm": "kmeans", "n_clusters": 2},
        }
        for ntype, params in standalone.items():
            with self.subTest(ntype):
                ir = self._single_node_ir(ntype, "Step", params)
                code = build_generated_python(ir, emit_plan(ir))
                self.assertNotIn("exported as a placeholder", code)
                compile(code, "<generated>", "exec")

        for ntype, ir in (
            ("feature_rank", self._train_then_rank_ir({"importance_type": "gain"})),
            ("evaluation", self._ml_chain_ir()),
            ("predict", self._predict_ir()),
        ):
            with self.subTest(ntype):
                code = build_generated_python(ir, emit_plan(ir))
                self.assertNotIn("exported as a placeholder", code)
                compile(code, "<generated>", "exec")

    def _rest_api_ir(self, rest_params):
        return {
            "workflow_id": 60,
            "workflow_name": "rest-api",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_json", "name": "Read Tickets", "node_id": 1,
                     "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "rest_api", "name": "POST Tickets", "node_id": 2,
                     "node_type": "misc", "position": {"x": 1, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}],
            },
            "order": ["a", "b"],
            "parameters": {"a": {"filepath": "tickets.json"}, "b": rest_params},
            "incoming": {"b": ["a"]},
        }

    def test_rest_api_sends_the_upstream_table_as_the_request_body(self):
        # Reported live: the export emitted url/headers/params and no body, so it
        # POSTed nothing and never referenced its own input frame — the one thing
        # this node exists to do.
        ir = self._rest_api_ir({
            "url": "https://api.example.com/tickets", "method": "POST",
            "upstream_body_format": "object",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_rest_api(", code)
        self.assertIn("def _format_upstream_json_body(", code)
        # The upstream frame is the body source.
        self.assertIn(
            "post_tickets_df, post_tickets_response_meta = run_rest_api(read_tickets_df,",
            code,
        )
        # The old body-less call must be gone.
        self.assertNotIn("post_tickets_response = requests.request(", code)
        compile(code, "<generated>", "exec")

    def test_rest_api_export_omits_the_browser_response_snapshot(self):
        # This node's saved formData carries `response` (a full snapshot of the
        # last call, plotly figure included) and `input_data`. run_rest_api reads
        # neither, and inlining them would add thousands of lines of dead data.
        ir = self._rest_api_ir({
            "url": "https://api.example.com/tickets", "method": "POST",
            "response": {"status": 201, "data": [{"id": 1}] * 50,
                         "figure": {"data": ["A_HUGE_PLOTLY_BLOB"]}},
            "input_data": {"parquet_file_id": 489, "figure": {"data": ["ANOTHER_BLOB"]}},
            "node_item_id": 442, "preview_max_rows": 5,
        })
        code = build_generated_python(ir, emit_plan(ir))
        literal = next(
            line for line in code.splitlines()
            if line.startswith("post_tickets_form_data = ")
        )
        for gone in ("A_HUGE_PLOTLY_BLOB", "ANOTHER_BLOB", "response", "input_data",
                     "node_item_id", "preview_max_rows"):
            self.assertNotIn(gone, literal)
        self.assertIn("'url': 'https://api.example.com/tickets'", literal)
        self.assertIn("'method': 'POST'", literal)

    def test_rest_api_form_keys_match_the_real_module(self):
        # Guards the keep-list against rest_api.py growing a request field:
        # re-derives every form_data key its request path reads.
        import ast
        import inspect

        from node_editor.save_code.emitters import _REST_API_FORM_KEYS
        from node_editor.utils.miscellaneous import rest_api as ra_mod

        tree = ast.parse(inspect.getsource(ra_mod))
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

        def keys_read(node, var):
            found = set()
            for c in ast.walk(node):
                if not isinstance(c, ast.Call):
                    continue
                if (isinstance(c.func, ast.Attribute) and c.func.attr == "get"
                        and isinstance(c.func.value, ast.Name)
                        and c.func.value.id == var and c.args
                        and isinstance(c.args[0], ast.Constant)):
                    found.add(c.args[0].value)
                if (isinstance(c.func, ast.Name) and c.func.id == "_first_form_value"
                        and c.args and isinstance(c.args[0], ast.Name)
                        and c.args[0].id == var):
                    found.update(
                        a.value for a in c.args[1:]
                        if isinstance(a, ast.Constant) and isinstance(a.value, str)
                    )
            return found

        read = set()
        for name in ("_build_request_kwargs", "_normalize_upstream_body_format"):
            read |= keys_read(funcs[name], "form_data")
        # _apply_auth pulls the whole auth object out and reads inside it; the
        # export passes it through wholesale, so only "auth" itself matters here.
        read |= keys_read(funcs["_apply_auth"], "form_data")
        self.assertEqual(
            read, set(_REST_API_FORM_KEYS),
            "_REST_API_FORM_KEYS is out of sync with rest_api.py",
        )

    def test_rest_api_request_matches_the_live_node(self):
        import base64
        import json
        import time
        import typing
        from unittest import mock
        from urllib.parse import urlparse

        import pandas as pd
        import requests

        from node_editor.save_code.embedded_helpers import helper_block
        from node_editor.utils.miscellaneous import rest_api as ra_mod

        ns = {
            "base64": base64, "json": json, "time": time, "pd": pd,
            "requests": requests, "urlparse": urlparse,
            **{n: getattr(typing, n) for n in
               ("Any", "Callable", "Dict", "List", "Optional", "Sequence", "Tuple", "Union")},
        }
        exec(compile(helper_block("rest_api"), "<block>", "exec"), ns)
        run_rest_api = ns["run_rest_api"]

        one = pd.DataFrame([{"ticket_id": "T001", "priority": "high", "hours": 1.5}])
        many = pd.DataFrame([
            {"ticket_id": "T001", "priority": "high", "hours": 1.5},
            {"ticket_id": "T002", "priority": "low", "hours": 8.0},
        ])
        dated = pd.DataFrame([{"ticket_id": "T003",
                               "opened": pd.Timestamp("2026-01-05T10:30:00")}])
        url = "https://api.example.com/tickets"

        cases = {
            "single row is one object": (one, {"url": url, "method": "POST"}),
            "many rows wrap in records": (many, {"url": url, "method": "POST"}),
            "array format": (many, {"url": url, "method": "POST",
                                    "upstream_body_format": "array"}),
            "array format, single row": (one, {"url": url, "method": "POST",
                                               "upstream_body_format": "array"}),
            "camelCase body format": (many, {"url": url, "method": "POST",
                                             "upstreamBodyFormat": "array"}),
            "timestamps serialise as iso": (dated, {"url": url, "method": "POST"}),
            "PUT": (one, {"url": url, "method": "PUT"}),
            "PATCH": (one, {"url": url, "method": "PATCH"}),
            "GET is coerced to POST": (one, {"url": url, "method": "GET"}),
            "missing method defaults POST": (one, {"url": url}),
            "headers and query params": (one, {
                "url": url, "method": "POST",
                "headers": [{"key": "X-Trace", "value": "abc"},
                            {"key": "", "value": "dropped"}],
                "queryParams": [{"key": "dry_run", "value": "1"}],
            }),
            "explicit Content-Type wins": (one, {
                "url": url, "method": "POST",
                "headers": [{"key": "content-type", "value": "application/vnd+json"}],
            }),
            "bearer auth": (one, {"url": url, "method": "POST",
                                  "auth": {"type": "bearer", "bearerToken": "tok123"}}),
            "basic auth": (one, {"url": url, "method": "POST",
                                 "auth": {"type": "basic", "username": "u",
                                          "password": "p"}}),
            "basic auth with JWT": (one, {"url": url, "method": "POST",
                                          "auth": {"type": "basic",
                                                   "bearerToken": "jwt9"}}),
            "apikey header": (one, {"url": url, "method": "POST",
                                    "auth": {"type": "apikey",
                                             "apiKey": {"key": "X-Key", "value": "k1"}}}),
            "apikey query": (one, {"url": url, "method": "POST",
                                   "auth": {"type": "apikey",
                                            "apiKey": {"key": "k", "value": "v",
                                                       "location": "query"}}}),
            "oauth token": (one, {"url": url, "method": "POST",
                                  "auth": {"type": "oauth", "oauthToken": "oa1"}}),
        }

        class FakeResponse:
            status_code = 201
            reason = "Created"
            headers = {"Content-Type": "application/json"}

            def json(self):
                return {"id": 101, "ok": True}

        def captured_call(df, form_data):
            """What the export WOULD send — no outbound request is made."""
            seen = {}

            def fake_request(method, u, **kwargs):
                seen.update({"method": method, "url": u, **kwargs})
                return FakeResponse()

            with mock.patch.object(requests, "request", side_effect=fake_request):
                run_rest_api(df.copy(), dict(form_data))
            return seen

        for label, (df, form_data) in cases.items():
            with self.subTest(label):
                with mock.patch.object(ra_mod, "_upstream_dataframe",
                                       return_value=df.copy()):
                    kw = ra_mod._build_request_kwargs(dict(form_data))
                live = {"method": kw.pop("method"), "url": kw.pop("url"), **kw}
                self.assertEqual(captured_call(df, form_data), live)

        errors = {
            "no url": (one, {"method": "POST"}),
            "url without scheme": (one, {"url": "api.example.com/x", "method": "POST"}),
            "url without host": (one, {"url": "https://", "method": "POST"}),
            "non-http scheme": (one, {"url": "ftp://x/y", "method": "POST"}),
        }
        for label, (df, form_data) in errors.items():
            with self.subTest(label):
                with mock.patch.object(ra_mod, "_upstream_dataframe",
                                       return_value=df.copy()):
                    with self.assertRaises(ValueError) as live_exc:
                        ra_mod._build_request_kwargs(dict(form_data))
                with self.assertRaises(ValueError) as exp_exc:
                    captured_call(df, form_data)
                self.assertEqual(str(exp_exc.exception), str(live_exc.exception))

        # An empty upstream frame is refused with the node's own wording.
        with self.assertRaises(ValueError) as exc:
            captured_call(pd.DataFrame(), {"url": url, "method": "POST"})
        self.assertEqual(
            str(exc.exception),
            "Upstream table is empty. Connect an upstream node and run it before sending.",
        )

    def test_get_api_export_is_unchanged_by_the_rest_api_work(self):
        # get_api shares _http_request_lines with the old rest_api path; only
        # rest_api was meant to change.
        ir = {
            "workflow_id": 61, "workflow_name": "get-api",
            "graph": {"nodes": [
                {"id": "a", "type": "get_api", "name": "Fetch", "node_id": 1,
                 "node_type": "data", "position": {"x": 0, "y": 0}},
            ], "edges": []},
            "order": ["a"],
            "parameters": {"a": {"url": "https://api.example.com/items",
                                 "headers": [{"key": "X-K", "value": "v"}]}},
            "incoming": {},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn('requests.request("GET", fetch_url,', code)
        self.assertIn("fetch_response.raise_for_status()", code)
        self.assertNotIn("run_rest_api", code)
        compile(code, "<generated>", "exec")

    def test_unsupported_node_type_is_dropped_not_placeholdered(self):
        # An "AI Assistant" utility node (or any node type emit_step doesn't
        # recognize) has no data effect worth exporting — it must disappear
        # from the plan entirely, and downstream nodes must see straight
        # through to its own upstream variable instead of an undefined one.
        ir = {
            "workflow_id": 4,
            "workflow_name": "with-ai-assistant",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "ai_assistant", "name": "AI Assistant", "node_id": 2, "node_type": "util", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "filter", "name": "Filter", "node_id": 3, "node_type": "data", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {},
                "c": {"filter_column": "x", "filter_operator": "eq", "filter_value": 1},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        plan = emit_plan(ir)
        types_in_plan = [step["type"] for step in plan]
        self.assertNotIn("ai_assistant", types_in_plan)
        self.assertEqual(len(plan), 2)

        code = build_generated_python(ir, plan)
        self.assertNotIn("Unsupported node type", code)
        self.assertNotIn("ai_assistant", code)
        # Filter reads straight from csv_df — the AI Assistant node in
        # between produced no variable of its own to reference.
        self.assertIn('_compare_values_for_equals(csv_df["x"], 1)', code)

        nb = build_notebook(ir, plan)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 2)

    def test_read_document_export_path_prefers_title_over_storage_name(self):
        from unittest.mock import MagicMock, patch

        from node_editor.save_code.ir import resolve_document_export_path

        fake_doc = MagicMock()
        fake_doc.title = "orders.json"
        fake_doc.file.name = "documents/orders_i7milRD.json"

        # The physical storage filename has a Django/Wagtail collision-
        # avoidance suffix baked in ("_i7milRD") — meaningless (and actively
        # misleading) once the file is re-placed locally next to the
        # exported script. The Document's title is the clean, original name
        # the user actually uploaded, and is what the export should use.
        with patch("wagtail.documents.models.Document.objects.get", return_value=fake_doc):
            path = resolve_document_export_path(123)
        self.assertEqual(path, "orders.json")

        fake_doc.title = ""
        with patch("wagtail.documents.models.Document.objects.get", return_value=fake_doc):
            path_without_title = resolve_document_export_path(123)
        self.assertEqual(path_without_title, "orders_i7milRD.json")

        # Wagtail's title field doesn't always keep the extension (a
        # document titled just "orders" is common) — the stored file's
        # extension must be reattached, or pd.read_json() gets a path with
        # no extension that won't match the real file sitting next to it.
        fake_doc.title = "orders"
        with patch("wagtail.documents.models.Document.objects.get", return_value=fake_doc):
            path_no_ext_title = resolve_document_export_path(123)
        self.assertEqual(path_no_ext_title, "orders.json")

    def test_ai_assistant_is_excluded_from_graph_stats_not_just_code(self):
        # The hidden system "ai_assistant" NodeItem (every workflow has one
        # for the chat AI Assistant feature, regardless of what the user put
        # on the canvas) must be excluded at the IR level — build_export_ir's
        # graph/order feed the "Nodes"/"Execution steps" counts shown in the
        # Save Code summary UI, so filtering it only in emit_plan (as done
        # for other unsupported node types) would still leave those counts
        # inflated and confusing even though the generated code was already
        # correct.
        from node_editor.save_code.constants import SKIP_TYPES, normalize_type

        self.assertIn("ai_assistant", SKIP_TYPES)
        self.assertIn(normalize_type("aiAssistant"), SKIP_TYPES)

    def test_requirements_include_plotly_and_lgbm(self):
        reqs = requirements_for_types(["bar_chart", "train", "fuzzy_join"])
        joined = "\n".join(reqs)
        self.assertIn("plotly", joined)
        self.assertIn("lightgbm", joined)
        self.assertIn("rapidfuzz", joined)
        self.assertEqual(normalize_type("if_else"), "condition_router")

    def test_write_sql_export_writes_then_rereads_the_table(self):
        ir = {
            "workflow_id": 7,
            "workflow_name": "load warehouse",
            "graph": {
                "nodes": [
                    {
                        "id": "read_csv1", "type": "read_csv", "name": "Orders",
                        "node_id": 1, "node_type": "sourceAnchor",
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "write_sql1", "type": "write_sql", "name": "Load",
                        "node_id": 2, "node_type": "sourceTargetAnchor",
                        "position": {"x": 200, "y": 0},
                    },
                ],
                "edges": [{"source": "read_csv1", "target": "write_sql1"}],
            },
            "order": ["read_csv1", "write_sql1"],
            "parameters": {
                "read_csv1": {"filepath": "orders.csv"},
                "write_sql1": {
                    "db_type": "postgresql",
                    "host": "db.example.com:6543",
                    "database": "warehouse",
                    "username": "loader",
                    "password": "${ENV:password}",
                    "table": "orders_daily",
                    "if_exists": "append",
                },
            },
            "incoming": {"write_sql1": ["read_csv1"]},
        }
        code = build_generated_python(ir, emit_plan(ir))

        self.assertIn("from sqlalchemy import create_engine", code)
        self.assertIn("from sqlalchemy.engine import URL", code)
        # A port embedded in the Host field wins over the (absent) port field,
        # same as _build_engine does at run time.
        self.assertIn('load_host = "db.example.com"', code)
        self.assertIn("load_port = 6543", code)
        self.assertIn('load_table = "orders_daily"', code)
        # The upstream frame is what gets written, and the destination table
        # (not those rows) is what the next step would consume.
        self.assertIn("orders_df.to_sql(", code)
        self.assertIn('if_exists="append"', code)
        self.assertIn("load_df = pd.read_sql_table(load_table, con=load_engine)", code)

        reqs = requirements_for_types(["write_sql"])
        joined = "\n".join(reqs)
        self.assertIn("sqlalchemy", joined)
        self.assertIn("psycopg2-binary", joined)

    def test_write_sql_export_flags_the_destructive_replace_mode(self):
        node = {"id": "write_sql1", "type": "write_sql", "name": "Load"}
        params = {"table": "orders", "if_exists": "replace", "host": "localhost"}
        lines = emit_step(node, params=params, incoming=["u"], in_var="orders_df", out_var="load_df")
        joined = "\n".join(lines)

        self.assertIn("DROPS", joined)
        self.assertIn('if_exists="replace"', joined)

    def test_write_sql_export_honors_return_full_table_off(self):
        node = {"id": "write_sql1", "type": "write_sql", "name": "Load"}
        params = {"table": "orders", "return_full_table": False}
        lines = emit_step(node, params=params, incoming=["u"], in_var="orders_df", out_var="load_df")
        joined = "\n".join(lines)

        self.assertIn("orders_df.to_sql(", joined)
        self.assertNotIn("read_sql_table", joined)
        self.assertIn("load_df = orders_df", joined)

    def test_report_export_writes_a_real_document(self):
        node = {"id": "report1", "type": "report", "name": "Q1 Report"}
        params = {"format": "pdf", "title": "Q1 Report", "author": "Analytics", "file_name": "q1"}
        joined = "\n".join(
            emit_step(node, params=params, incoming=["u"], in_var="orders_df", out_var="q1_report_df")
        )

        self.assertIn("from reportlab.lib.pagesizes import A4", joined)
        self.assertIn('q1_report_path = "q1.pdf"', joined)
        self.assertIn("SimpleDocTemplate(q1_report_path", joined)
        # The canvas report embeds chart figures and an LLM narrative, neither
        # of which exists outside the app — the export must say so rather than
        # look like it reproduced the whole thing.
        self.assertIn("#", joined)
        self.assertIn("orders_df", joined)

    def test_report_export_switches_library_with_the_format(self):
        node = {"id": "report1", "type": "report", "name": "Q1 Report"}
        joined = "\n".join(
            emit_step(
                node,
                params={"format": "docx", "file_name": "q1"},
                incoming=["u"],
                in_var="orders_df",
                out_var="q1_report_df",
            )
        )
        self.assertIn("from docx import Document as _DocxDocument", joined)
        self.assertIn('q1_report_path = "q1.docx"', joined)
        self.assertNotIn("reportlab", joined)

    def test_report_requirements_cover_both_writers(self):
        joined = "\n".join(requirements_for_types(["report"]))
        self.assertIn("reportlab", joined)
        self.assertIn("python-docx", joined)

    def test_send_mail_export_sends_over_smtp_with_the_table_attached(self):
        """
        The live node sends over SMTP on an app password that belongs to the
        Ruzivoflow deployment, not to whoever downloads this script — so the
        export emits the standard-library equivalent, with credentials read
        from the environment rather than baked in.
        """
        node = {"id": "mail1", "type": "send_mail", "name": "Email Client"}
        params = {
            "to": "client@example.com, ops@example.com",
            "cc": "manager@example.com",
            "subject": "Q1 numbers",
            "body": "Here you go.",
            "attach_output": True,
            "attachment_format": "excel",
            "attachment_name": "q1 signups",
        }
        joined = "\n".join(
            emit_step(node, params=params, incoming=["agg1"], in_var="agg_df", out_var="mail_df")
        )

        self.assertIn("mail_to = ['client@example.com', 'ops@example.com']", joined)
        self.assertIn("mail_cc = ['manager@example.com']", joined)
        self.assertIn('mail_subject = "Q1 numbers"', joined)
        self.assertIn('mail_attachment_path = "q1_signups.xlsx"', joined)
        self.assertIn("mail_df.to_excel(mail_attachment_path, index=False)", joined)
        self.assertIn("smtplib.SMTP(", joined)
        self.assertIn("mail_smtp.send_message(mail_message)", joined)
        # No secret is emitted — the credentials are environment lookups.
        self.assertIn("os.environ['SMTP_PASSWORD']", joined)
        # The table still flows on: the send does not truncate the pipeline.
        self.assertIn("mail_df = agg_df", joined)

    def test_send_mail_export_omits_the_attachment_when_it_is_turned_off(self):
        node = {"id": "mail1", "type": "send_mail", "name": "Notify"}
        joined = "\n".join(
            emit_step(
                node,
                params={"to": "ops@example.com", "subject": "Run finished", "attach_output": False},
                incoming=["agg1"],
                in_var="agg_df",
                out_var="notify_df",
            )
        )

        self.assertNotIn("add_attachment", joined)
        self.assertNotIn("attachment_path", joined)
        self.assertIn("smtplib.SMTP(", joined)

    def test_send_mail_export_defaults_to_the_no_reply_from_address(self):
        node = {"id": "mail1", "type": "send_mail", "name": "Notify"}
        joined = "\n".join(
            emit_step(
                node,
                params={"to": "ops@example.com", "subject": "Hi"},
                incoming=["a"],
                in_var="a_df",
                out_var="notify_df",
            )
        )
        self.assertIn("noreply@ruzivoflow.com", joined)
        self.assertIn("notify_message['Reply-To'] = notify_from", joined)

    def test_send_mail_export_is_valid_python(self):
        """The emitted lines have to parse — they are handed to the user as a script."""
        import ast

        lines = emit_step(
            {"id": "mail1", "type": "send_mail", "name": "Mail"},
            params={
                "to": "a@b.com", "subject": "Hi", "body": "Line one\nLine two",
                "attach_output": True, "attachment_format": "csv",
            },
            incoming=["agg1"], in_var="agg_df", out_var="mail_df",
        )
        preamble = (
            "import os\nimport smtplib\nfrom email.message import EmailMessage\n"
            "import pandas as pd\nagg_df = pd.DataFrame()\n"
        )
        ast.parse(preamble + "\n".join(lines))

    def test_send_mail_requirements_cover_the_excel_writer(self):
        self.assertIn("openpyxl", "\n".join(requirements_for_types(["send_mail"])))

    def test_pick_and_truthy(self):
        self.assertEqual(pick({"a": 1}, "missing", "a"), 1)
        self.assertTrue(truthy("yes"))
        self.assertFalse(truthy(None, default=False))


if __name__ == "__main__":
    unittest.main()
