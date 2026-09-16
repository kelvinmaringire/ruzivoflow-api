"""
Editing an existing canvas: reconcile against what is there, don't re-plan.

Reported live (Titanic workflow, Kaggle score 0.56220): asked to improve an
existing pipeline, the assistant described re-wiring the existing Split Data
and Predict nodes to read from newly added feature-engineering nodes — and
every one of those wires was rejected, because a plan could only ever ADD
connections. Split Data already had its single input filled, so "feed it the
cleaned data instead" came out as a second input and was dropped. The assistant
then explained a plan it had not actually applied.

Three things had to change, and this module covers all three:

  - the snapshot has to say enough for a plan to tell reuse from replace
    (configured? what feeds it? any room left on its inputs?),
  - a plan needs operations for reconfigure / rewire / disconnect / delete,
  - and the pre-flight validator has to judge cardinality against the graph as
    it will be once those removals land, not as it is now.
"""
from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from node_editor.ai_assistant.assistant import (
    _normalize_edit_ops,
    _spec_has_work,
    build_workflow_snapshot,
    find_invalid_edges,
    materialize_graph,
    plan_to_spec,
)
from node_editor.ai_assistant.connection_rules import free_input_slots, input_port_count
from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow


def _fake_template(node_html_id):
    return SimpleNamespace(html_id=node_html_id)


class InputCapacityTestCase(SimpleTestCase):
    """What the snapshot's max_inputs/free_input_slots are built from."""

    def test_source_node_accepts_nothing(self):
        self.assertEqual(input_port_count("read_csv"), 0)

    def test_single_input_node(self):
        self.assertEqual(input_port_count("split_data"), 1)

    def test_two_input_node(self):
        self.assertEqual(input_port_count("merge"), 2)

    def test_unknown_type_has_no_capacity(self):
        self.assertEqual(input_port_count("not_a_node"), 0)
        self.assertEqual(free_input_slots("not_a_node"), 0)

    def test_free_slots_drop_as_sources_attach(self):
        self.assertEqual(free_input_slots("merge"), 2)
        self.assertEqual(free_input_slots("merge", ["read_csv"]), 1)
        self.assertEqual(free_input_slots("merge", ["read_csv", "read_excel"]), 0)

    def test_full_single_input_node_reports_zero(self):
        self.assertEqual(free_input_slots("split_data", ["read_csv"]), 0)

    def test_free_slots_agrees_with_evaluate_connection(self):
        # The number the Planner is shown has to mean the same thing the edge
        # gate enforces, or "there is room" and "the wire is accepted" diverge.
        from node_editor.ai_assistant.connection_rules import evaluate_connection

        allowed, _ = evaluate_connection("read_csv", "split_data", ["read_excel"])
        self.assertFalse(allowed)
        self.assertEqual(free_input_slots("split_data", ["read_excel"]), 0)


class PromptTemplateTestCase(SimpleTestCase):
    """prompt.txt is str.format()ed, so every literal brace in it has to be
    doubled. A single one is not a typo you notice later — it raises KeyError on
    the way to building the prompt and takes down every assistant request,
    regardless of what the user asked for. Documenting the JSON edit operations
    in the template is exactly the kind of edit that introduces one."""

    def test_template_still_formats(self):
        from node_editor.ai_assistant.assistant import build_prompt

        prompt = build_prompt({
            "catalog": [],
            "previews": [],
            "snapshot": {"nodes": [], "edges": []},
        })
        self.assertIn("Catalog nodes:", prompt)

    def test_template_documents_the_edit_operations(self):
        from node_editor.ai_assistant.assistant import build_prompt

        prompt = build_prompt({
            "catalog": [],
            "previews": [],
            "snapshot": {"nodes": [], "edges": []},
        })
        for operation in ('"updates"', '"disconnect"', '"delete"'):
            self.assertIn(operation, prompt)
        # The add/replace distinction is the thing the Planner kept getting wrong.
        self.assertIn("REPLACES", prompt)
        self.assertIn("free_input_slots", prompt)


class NormalizeEditOpsTestCase(SimpleTestCase):
    def test_extracts_nothing_from_a_plain_plan(self):
        updates, deletes, disconnects, rewire_edges = _normalize_edit_ops({"steps": []})
        self.assertEqual((updates, deletes, disconnects, rewire_edges), ([], [], [], []))

    def test_update_with_from_becomes_rewire_edges(self):
        updates, _, _, rewire_edges = _normalize_edit_ops({
            "updates": [{"html_id": "split1", "from": ["n_new_1"]}],
        })
        self.assertEqual(updates[0]["html_id"], "split1")
        self.assertEqual(updates[0]["rewire"], ["n_new_1"])
        self.assertEqual(rewire_edges, [{"from": "n_new_1", "to": "split1", "kind": "__rewire__"}])

    def test_empty_from_is_kept_as_a_detach(self):
        # "from": [] has to survive normalization as an explicit instruction;
        # treating it as "absent" would silently ignore a detach request.
        updates, _, _, rewire_edges = _normalize_edit_ops({
            "updates": [{"html_id": "split1", "from": []}],
        })
        self.assertEqual(updates[0]["rewire"], [])
        self.assertEqual(rewire_edges, [])

    def test_update_without_from_carries_no_rewire_marker(self):
        updates, _, _, _ = _normalize_edit_ops({
            "updates": [{"html_id": "split1", "form_data": {"test_size": 0.3}}],
        })
        self.assertNotIn("rewire", updates[0])
        self.assertEqual(updates[0]["form_data"], {"test_size": 0.3})

    def test_name_is_truncated_to_the_column_limit(self):
        updates, _, _, _ = _normalize_edit_ops({
            "updates": [{"html_id": "split1", "name": "A very long node name indeed"}],
        })
        self.assertEqual(len(updates[0]["name"]), 15)

    def test_deletes_accept_bare_ids_and_objects_and_dedupe(self):
        _, deletes, _, _ = _normalize_edit_ops({
            "delete": ["a", {"html_id": "b"}, "a", "  "],
        })
        self.assertEqual(deletes, ["a", "b"])

    def test_disconnect_requires_both_endpoints(self):
        _, _, disconnects, _ = _normalize_edit_ops({
            "disconnect": [{"from": "a", "to": "b"}, {"from": "c"}],
        })
        self.assertEqual(disconnects, [{"from": "a", "to": "b"}])

    def test_malformed_entries_are_ignored_not_fatal(self):
        updates, deletes, disconnects, _ = _normalize_edit_ops({
            "updates": ["nope", {}, {"html_id": ""}],
            "delete": None,
            "disconnect": "nope",
        })
        self.assertEqual((updates, deletes, disconnects), ([], [], []))

    def test_plan_to_spec_carries_the_ops_through(self):
        spec = plan_to_spec({
            "steps": [{"ref": "n1", "node_html_id": "cleaning", "from": []}],
            "updates": [{"html_id": "split1", "from": ["n1"]}],
            "delete": ["old1"],
            "disconnect": [{"from": "a", "to": "b"}],
        })
        self.assertEqual(spec["delete"], ["old1"])
        self.assertEqual(spec["disconnect"], [{"from": "a", "to": "b"}])
        self.assertIn({"from": "n1", "to": "split1", "kind": "__rewire__"}, spec["edges"])

    def test_spec_has_work_sees_edit_only_plans(self):
        # An edit-only plan creates no nodes; gating the canvas stage on "nodes"
        # alone is what would make a pure rewire silently do nothing.
        self.assertTrue(_spec_has_work({"nodes": [], "updates": [{"html_id": "x"}]}))
        self.assertTrue(_spec_has_work({"nodes": [], "delete": ["x"]}))
        self.assertTrue(_spec_has_work({"nodes": [], "disconnect": [{"from": "a", "to": "b"}]}))
        self.assertFalse(_spec_has_work({"nodes": [], "updates": [], "delete": []}))


class FindInvalidEdgesWithRemovalsTestCase(SimpleTestCase):
    """The reported bug, at the layer that caused it.

    Cardinality is judged against the graph as it WILL be. Seeded from the raw
    snapshot instead, a legitimate rewire looks like a second input: the plan
    says "this node should read from the cleaned data now", the validator still
    sees the old wire, calls the port full, and rejects the new edge — then both
    correction attempts are spent failing to fix a plan that was already right.
    """

    SNAPSHOT = {
        "nodes": [
            {"html_id": "reader1", "original_id": "read_csv"},
            {"html_id": "split1", "original_id": "split_data"},
        ],
        "edges": [{"sourceId": "reader1", "targetId": "split1"}],
    }

    def _invalid(self, spec):
        with patch(
            "node_editor.ai_assistant.assistant.resolve_node_template",
            side_effect=_fake_template,
        ):
            return find_invalid_edges(spec, self.SNAPSHOT)

    def test_plain_second_input_is_still_rejected(self):
        spec = plan_to_spec({
            "steps": [{"ref": "n1", "node_html_id": "cleaning", "from": ["reader1"]}],
        })
        spec["edges"].append({"from": "n1", "to": "split1"})
        invalid = self._invalid(spec)
        self.assertEqual(len(invalid), 1)
        self.assertIn("only one incoming connection", invalid[0]["reason"])

    def test_rewiring_the_same_node_is_accepted(self):
        spec = plan_to_spec({
            "steps": [{"ref": "n1", "node_html_id": "cleaning", "from": ["reader1"]}],
            "updates": [{"html_id": "split1", "from": ["n1"]}],
        })
        self.assertEqual(self._invalid(spec), [])

    def test_explicit_disconnect_frees_the_port(self):
        spec = plan_to_spec({
            "steps": [{"ref": "n1", "node_html_id": "cleaning", "from": ["reader1"]}],
            "disconnect": [{"from": "reader1", "to": "split1"}],
        })
        spec["edges"].append({"from": "n1", "to": "split1"})
        self.assertEqual(self._invalid(spec), [])

    def test_deleting_the_old_source_frees_the_port(self):
        spec = plan_to_spec({
            "steps": [{"ref": "n1", "node_html_id": "cleaning", "from": []}],
            "delete": ["reader1"],
        })
        spec["edges"].append({"from": "n1", "to": "split1"})
        self.assertEqual(self._invalid(spec), [])

    def test_a_deleted_node_is_not_a_usable_endpoint(self):
        spec = plan_to_spec({
            "steps": [{"ref": "n1", "node_html_id": "cleaning", "from": ["reader1"]}],
            "delete": ["reader1"],
        })
        # Unresolvable endpoints are skipped rather than reported, matching how
        # every other unknown ref behaves — the edge simply never gets made.
        self.assertEqual(self._invalid(spec), [])


class ApplyEditOpsTestCase(TestCase):
    """materialize_graph's edit pass, against real rows."""

    def setUp(self):
        self.user = User.objects.create_user(username="recon-user", password="pass")
        self.icon_image = Image.objects.create(
            title="Icon", file=get_test_image_file(filename="icon.jpg"),
        )
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-file", header_class="bg-data",
        )
        for html_id, name in (
            ("read_csv", "Read CSV"),
            ("cleaning", "Cleaning"),
            ("split_data", "Split Data"),
            ("feature_select", "Feature Select"),
            ("bar_chart", "Bar Chart"),
            ("ai_assistant", "AI Assistant"),
        ):
            Node.objects.create(
                name=name, category=self.category, html_id=html_id,
                type="data", icon=self.icon_image, order=1,
            )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")

    def _node(self, html_id, original_id, *, form_data=None, name=None):
        template = Node.objects.get(html_id=original_id)
        return NodeItem.objects.create(
            workflow=self.workflow,
            node=template,
            original_name=template.name,
            original_id=original_id,
            name=(name or template.name)[:15],
            html_id=html_id,
            icon=template.icon,
            type=template.type,
            style_object={"left": "10px", "top": "10px"},
            formData=form_data or {},
            response_data={},
        )

    def _connect(self, source, target):
        return Connection.objects.create(
            workflow=self.workflow, sourceId=source, targetId=target,
        )

    def _apply(self, plan):
        return materialize_graph(self.workflow, plan_to_spec(plan))

    # --- reconfigure ---------------------------------------------------------

    def test_update_merges_form_data_over_what_is_stored(self):
        self._node("split1", "split_data", form_data={"test_size": 0.2, "shuffle": True})
        _, _, _, _, edits = self._apply({
            "updates": [{"html_id": "split1", "form_data": {"test_size": 0.3}}],
        })

        stored = NodeItem.objects.get(html_id="split1").formData
        self.assertEqual(stored["test_size"], 0.3)
        # An update names only what it is changing; untouched keys survive.
        self.assertIs(stored["shuffle"], True)
        self.assertEqual(len(edits["updated_items"]), 1)

    def test_update_can_rename(self):
        self._node("split1", "split_data", name="Split")
        self._apply({"updates": [{"html_id": "split1", "name": "Train/Test"}]})
        self.assertEqual(NodeItem.objects.get(html_id="split1").name, "Train/Test")

    def test_update_of_a_missing_node_is_ignored(self):
        _, _, _, _, edits = self._apply({
            "updates": [{"html_id": "nope", "form_data": {"x": 1}}],
        })
        self.assertEqual(edits["updated_items"], [])

    def test_reconfigured_node_is_reported_when_still_incomplete(self):
        # An update can leave a node under-configured just as a new node can, so
        # it goes through the same required-field check and gets flagged back.
        self._node("chart1", "bar_chart")
        _, _, _, incomplete, _ = self._apply({
            "updates": [{"html_id": "chart1", "name": "Fares"}],
        })
        self.assertEqual([n["html_id"] for n in incomplete], ["chart1"])
        self.assertIn("x_column", incomplete[0]["missing"])

    def test_reconfigured_node_is_not_flagged_once_complete(self):
        self._node("chart1", "bar_chart")
        _, _, _, incomplete, _ = self._apply({
            "updates": [
                {"html_id": "chart1", "form_data": {"x_column": "Pclass", "y_column": "Fare"}},
            ],
        })
        self.assertEqual(incomplete, [])

    # --- rewire --------------------------------------------------------------

    def test_rewire_replaces_the_incoming_connection(self):
        """The Titanic case end to end: feed an existing, already-fed node from
        a newly created one, on a node with exactly one input port."""
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, connections, rejected, _, edits = self._apply({
            "steps": [{"ref": "n1", "node_html_id": "cleaning", "from": ["reader1"]}],
            "updates": [{"html_id": "split1", "from": ["n1"]}],
        })

        self.assertEqual(rejected, [])
        clean = NodeItem.objects.get(original_id="cleaning")
        sources = set(
            Connection.objects.filter(workflow=self.workflow, targetId="split1")
            .values_list("sourceId", flat=True)
        )
        self.assertEqual(sources, {clean.html_id})
        self.assertEqual(
            [(c["sourceId"], c["targetId"]) for c in edits["removed_connections"]],
            [("reader1", "split1")],
        )
        self.assertIn(("reader1", clean.html_id), [(c.sourceId, c.targetId) for c in connections])

    def test_rewire_to_empty_detaches_the_node(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        self._apply({"updates": [{"html_id": "split1", "from": []}]})
        self.assertFalse(
            Connection.objects.filter(workflow=self.workflow, targetId="split1").exists()
        )

    def test_rewire_restating_the_current_source_is_a_no_op(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, rejected, _, _ = self._apply({
            "updates": [{"html_id": "split1", "from": ["reader1"]}],
        })

        self.assertEqual(rejected, [])
        sources = list(
            Connection.objects.filter(workflow=self.workflow, targetId="split1")
            .values_list("sourceId", flat=True)
        )
        self.assertEqual(sources, ["reader1"])

    # --- disconnect ----------------------------------------------------------

    def test_disconnect_cuts_one_wire_and_keeps_both_nodes(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, _, _, edits = self._apply({
            "disconnect": [{"from": "reader1", "to": "split1"}],
        })

        self.assertFalse(Connection.objects.filter(workflow=self.workflow).exists())
        self.assertEqual(len(edits["removed_connections"]), 1)
        self.assertEqual(NodeItem.objects.filter(workflow=self.workflow).count(), 2)

    # --- delete --------------------------------------------------------------

    def test_delete_removes_the_node_and_its_wires(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, _, _, edits = self._apply({"delete": ["split1"]})

        self.assertFalse(NodeItem.objects.filter(html_id="split1").exists())
        self.assertFalse(Connection.objects.filter(workflow=self.workflow).exists())
        self.assertEqual([d["html_id"] for d in edits["deleted_nodes"]], ["split1"])

    def test_delete_is_refused_when_something_downstream_depends_on_it(self):
        """"Delete only if necessary" — a node whose output still feeds someone
        is not safe to drop, and refusing loudly beats leaving a dangling node."""
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, _, _, edits = self._apply({"delete": ["reader1"]})

        self.assertTrue(NodeItem.objects.filter(html_id="reader1").exists())
        self.assertEqual(edits["deleted_nodes"], [])
        self.assertEqual(len(edits["refused"]), 1)
        self.assertIn("split1", edits["refused"][0]["reason"])

    def test_delete_is_allowed_when_the_dependent_goes_too(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, _, _, edits = self._apply({"delete": ["reader1", "split1"]})

        self.assertFalse(NodeItem.objects.filter(workflow=self.workflow).exists())
        self.assertEqual(edits["refused"], [])

    def test_delete_is_allowed_when_the_dependent_is_rewired_in_the_same_plan(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, rejected, _, edits = self._apply({
            "steps": [{"ref": "n1", "node_html_id": "read_csv", "from": []}],
            "updates": [{"html_id": "split1", "from": ["n1"]}],
            "delete": ["reader1"],
        })

        self.assertEqual(rejected, [])
        self.assertEqual(edits["refused"], [])
        self.assertFalse(NodeItem.objects.filter(html_id="reader1").exists())
        new_reader = NodeItem.objects.get(original_id="read_csv")
        sources = list(
            Connection.objects.filter(workflow=self.workflow, targetId="split1")
            .values_list("sourceId", flat=True)
        )
        self.assertEqual(sources, [new_reader.html_id])

    def test_a_rewire_onto_a_doomed_source_is_refused_and_changes_nothing(self):
        """A rewire that cannot be carried out must not destroy the wiring it
        was replacing. Clearing split1's input and then failing to attach the
        replacement (because the replacement is being deleted in the same plan)
        would leave it with no input at all — worse than what it had."""
        self._node("reader1", "read_csv")
        self._node("reader2", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, _, _, edits = self._apply({
            "updates": [{"html_id": "split1", "from": ["reader2"]}],
            "delete": ["reader1", "reader2"],
        })

        reasons = " ".join(r["reason"] for r in edits["refused"])
        self.assertIn("Cannot rewire", reasons)
        # The existing wiring is untouched, so deleting its source is refused too.
        self.assertIn("still feeds", reasons)
        self.assertTrue(NodeItem.objects.filter(html_id="reader1").exists())
        sources = list(
            Connection.objects.filter(workflow=self.workflow, targetId="split1")
            .values_list("sourceId", flat=True)
        )
        self.assertEqual(sources, ["reader1"])

    def test_a_rewire_onto_an_unknown_node_is_refused(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, _, _, edits = self._apply({
            "updates": [{"html_id": "split1", "from": ["ghost"]}],
        })

        self.assertIn("Cannot rewire", edits["refused"][0]["reason"])
        sources = list(
            Connection.objects.filter(workflow=self.workflow, targetId="split1")
            .values_list("sourceId", flat=True)
        )
        self.assertEqual(sources, ["reader1"])

    def test_delete_is_allowed_when_the_dependent_is_detached_on_purpose(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._connect("reader1", "split1")

        _, _, _, _, edits = self._apply({
            "updates": [{"html_id": "split1", "from": []}],
            "delete": ["reader1"],
        })

        self.assertEqual(edits["refused"], [])
        self.assertFalse(NodeItem.objects.filter(html_id="reader1").exists())
        self.assertTrue(NodeItem.objects.filter(html_id="split1").exists())

    def test_delete_of_a_missing_node_is_refused_not_silent(self):
        _, _, _, _, edits = self._apply({"delete": ["ghost"]})
        self.assertEqual(len(edits["refused"]), 1)
        self.assertIn("No such node", edits["refused"][0]["reason"])

    # --- protected nodes -----------------------------------------------------

    def test_editor_managed_nodes_cannot_be_deleted(self):
        self._node("ai1", "ai_assistant")
        _, _, _, _, edits = self._apply({"delete": ["ai1"]})

        self.assertTrue(NodeItem.objects.filter(html_id="ai1").exists())
        self.assertIn("cannot be deleted", edits["refused"][0]["reason"])

    def test_editor_managed_nodes_cannot_be_reconfigured(self):
        self._node("ai1", "ai_assistant", form_data={"prompt": "keep me"})
        _, _, _, _, edits = self._apply({
            "updates": [{"html_id": "ai1", "form_data": {"prompt": "clobbered"}}],
        })

        self.assertEqual(NodeItem.objects.get(html_id="ai1").formData["prompt"], "keep me")
        self.assertIn("cannot be reconfigured", edits["refused"][0]["reason"])

    # --- creation still works ------------------------------------------------

    def test_a_create_only_plan_is_unaffected(self):
        created, connections, rejected, _, edits = self._apply({
            "steps": [
                {"ref": "n1", "node_html_id": "read_csv", "from": []},
                {"ref": "n2", "node_html_id": "cleaning", "from": ["n1"]},
            ],
        })

        self.assertEqual(len(created), 2)
        self.assertEqual(len(connections), 1)
        self.assertEqual(rejected, [])
        self.assertEqual(edits["deleted_nodes"], [])
        self.assertEqual(edits["removed_connections"], [])


class WorkflowSnapshotTestCase(TestCase):
    """What the Planner is shown of the existing canvas.

    Before this, a node was reported as its html_id, type and the LIST OF KEYS
    in its form_data — which cannot distinguish a configured node from an
    unconfigured one (a schema_pipeline with every step disabled has the same
    key as a real one), says nothing about what feeds it, and gives no way to
    tell whether another wire would even be accepted.
    """

    def setUp(self):
        self.user = User.objects.create_user(username="snap-user", password="pass")
        self.icon_image = Image.objects.create(
            title="Icon", file=get_test_image_file(filename="icon.jpg"),
        )
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-file", header_class="bg-data",
        )
        for html_id, name in (
            ("read_csv", "Read CSV"),
            ("split_data", "Split Data"),
            ("merge", "Merge"),
            ("bar_chart", "Bar Chart"),
            ("ai_assistant", "AI Assistant"),
        ):
            Node.objects.create(
                name=name, category=self.category, html_id=html_id,
                type="data", icon=self.icon_image, order=1,
            )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")

    def _node(self, html_id, original_id, *, form_data=None):
        template = Node.objects.get(html_id=original_id)
        return NodeItem.objects.create(
            workflow=self.workflow, node=template, original_name=template.name,
            original_id=original_id, name=template.name[:15], html_id=html_id,
            icon=template.icon, type=template.type,
            style_object={"left": "10px", "top": "10px"},
            formData=form_data or {}, response_data={},
        )

    def _by_id(self):
        return {n["html_id"]: n for n in build_workflow_snapshot(self.workflow)["nodes"]}

    def test_reports_wiring_in_both_directions(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        Connection.objects.create(
            workflow=self.workflow, sourceId="reader1", targetId="split1",
        )
        nodes = self._by_id()

        self.assertEqual(nodes["reader1"]["outputs"], ["split1"])
        self.assertEqual(nodes["reader1"]["inputs"], [])
        self.assertEqual(nodes["split1"]["inputs"], ["reader1"])

    def test_reports_remaining_input_capacity(self):
        self._node("reader1", "read_csv")
        self._node("split1", "split_data")
        self._node("merge1", "merge")
        Connection.objects.create(
            workflow=self.workflow, sourceId="reader1", targetId="split1",
        )
        Connection.objects.create(
            workflow=self.workflow, sourceId="reader1", targetId="merge1",
        )
        nodes = self._by_id()

        self.assertEqual(nodes["split1"]["max_inputs"], 1)
        self.assertEqual(nodes["split1"]["free_input_slots"], 0)
        self.assertEqual(nodes["merge1"]["max_inputs"], 2)
        self.assertEqual(nodes["merge1"]["free_input_slots"], 1)

    def test_reports_whether_each_node_is_configured(self):
        self._node("chart1", "bar_chart")
        self._node("chart2", "bar_chart", form_data={"x_column": "Pclass", "y_column": "Fare"})
        nodes = self._by_id()

        self.assertIs(nodes["chart1"]["configured"], False)
        self.assertIn("x_column", nodes["chart1"]["missing_fields"])
        self.assertIs(nodes["chart2"]["configured"], True)
        self.assertEqual(nodes["chart2"]["missing_fields"], [])

    def test_reports_form_data_values_not_just_keys(self):
        self._node("split1", "split_data", form_data={"test_size": 0.25})
        self.assertEqual(self._by_id()["split1"]["form_data"]["test_size"], 0.25)

    def test_form_data_omits_the_internal_node_item_id(self):
        item = self._node("split1", "split_data", form_data={"test_size": 0.25})
        item.formData["node_item_id"] = item.id
        item.save(update_fields=["formData"])
        self.assertNotIn("node_item_id", self._by_id()["split1"]["form_data"])

    def test_long_collections_are_abbreviated_rather_than_pasted_whole(self):
        # A full cleaning/schema pipeline is dozens of shaped steps; reproducing
        # every one for every node would crowd out the rest of the prompt.
        self._node("split1", "split_data", form_data={"cols": [f"c{i}" for i in range(50)]})
        summarized = self._by_id()["split1"]["form_data"]["cols"]
        self.assertLess(len(summarized), 50)
        self.assertIn("more", summarized[-1])

    def test_marks_editor_managed_nodes_as_protected(self):
        self._node("ai1", "ai_assistant")
        self._node("split1", "split_data")
        nodes = self._by_id()
        self.assertIs(nodes["ai1"]["protected"], True)
        self.assertIs(nodes["split1"]["protected"], False)
