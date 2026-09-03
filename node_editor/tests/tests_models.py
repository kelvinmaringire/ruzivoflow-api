from django.test import TestCase
from django.contrib.auth.models import User
from wagtail.images.tests.utils import get_test_image_file
from wagtail.images.models import Image
from wagtail.documents.models import Document

from node_editor.models import NodeCategory, Node, Workflow, NodeItem, Connection


class NodeModelsTestCase(TestCase):
    def setUp(self):
        # Create a test user
        self.user = User.objects.create_user(username="testuser", password="pass")

        # Create test images
        image_file = get_test_image_file(filename="icon.jpg")
        self.icon_image = Image.objects.create(title="Icon Image", file=image_file)

        # Create NodeCategory
        self.category = NodeCategory.objects.create(
            name="Category 1",
            icon="fa-star",
            description="Test category",
            header_class="bg-test"
        )

        # Create Node
        self.node = Node.objects.create(
            name="Node 1",
            category=self.category,
            html_id="node1",
            type="type1",
            icon=self.icon_image,
            order=1
        )

        # Create Workflow
        self.workflow = Workflow.objects.create(
            user=self.user,
            name="Workflow 1",
            description="Test workflow"
        )

        # Create NodeItems
        self.node_item1 = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node,
            original_name="Node 1",
            original_id="nid1",
            name="Node Item 1",
            html_id="item1",
            type="type1",
            icon=self.icon_image
        )
        self.node_item2 = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node,
            parent=self.node_item1,
            original_name="Node 2",
            original_id="nid2",
            name="Node Item 2",
            html_id="item2",
            type="type2",
            icon=self.icon_image
        )

        # Create Connection
        self.connection = Connection.objects.create(
            workflow=self.workflow,
            sourceId=self.node_item1.html_id,
            targetId=self.node_item2.html_id
        )

        # Create a Document
        self.document = Document.objects.create(title=self.node_item1.html_id, file=image_file)

    def test_node_category_creation(self):
        # Not a global count: migration 0011 seeds the real categories, so the
        # table is never empty. Assert on the one this test made instead.
        self.assertEqual(NodeCategory.objects.filter(name="Category 1").count(), 1)
        self.assertEqual(str(self.category), "Category 1")

    def test_node_creation(self):
        self.assertEqual(Node.objects.count(), 1)
        self.assertEqual(str(self.node), "Node 1")
        self.assertEqual(self.node.category, self.category)

    def test_workflow_creation(self):
        self.assertEqual(Workflow.objects.count(), 1)
        self.assertEqual(str(self.workflow), "Workflow 1")
        self.assertEqual(self.workflow.user, self.user)

    def test_node_item_hierarchy(self):
        # Parent-child relationship
        self.assertEqual(self.node_item2.parent, self.node_item1)
        ancestors = self.node_item2.get_ancestors()
        self.assertIn(self.node_item1, ancestors)
        descendants = self.node_item1.get_descendants()
        self.assertIn(self.node_item2, descendants)

    def test_connection_creation(self):
        self.assertEqual(Connection.objects.count(), 1)
        self.assertEqual(str(self.connection), f"{self.node_item1.html_id} -> {self.node_item2.html_id}")

    def test_node_item_delete_removes_connections_and_documents(self):
        # Ensure connection and document exist
        self.assertEqual(Connection.objects.filter(sourceId="item1").count(), 1)
        self.assertEqual(Document.objects.filter(title="item1").count(), 1)

        # Delete NodeItem 1
        self.node_item1.delete()

        # Connections where node was source or target should be deleted
        self.assertEqual(Connection.objects.filter(sourceId="item1").count(), 0)
        self.assertEqual(Connection.objects.filter(targetId="item1").count(), 0)

        # Document with title = html_id should be deleted
        self.assertEqual(Document.objects.filter(title="item1").count(), 0)

        # NodeItem itself should be deleted
        self.assertFalse(NodeItem.objects.filter(html_id="item1").exists())

    def test_workflow_delete_removes_node_documents_without_calling_node_delete(self):
        """Workflow CASCADE must not leave parquet/model files when nodes are bulk-deleted."""
        workflow = Workflow.objects.create(user=self.user, name="WF cleanup")
        node_item = NodeItem.objects.create(
            workflow=workflow,
            node=self.node,
            original_name="Reader",
            original_id="read_csv",
            name="Reader",
            html_id="wf_parquet_node",
            type="type1",
            icon=self.icon_image,
            response_data={"parquet_file_id": 999},
        )
        image_file = get_test_image_file(filename="parquet.bin")
        doc = Document.objects.create(title="wf_parquet_node", file=image_file)
        node_item.response_data = {"parquet_file_id": doc.id}
        node_item.save(update_fields=["response_data"])

        workflow.delete()

        self.assertFalse(Workflow.objects.filter(pk=workflow.pk).exists())
        self.assertFalse(NodeItem.objects.filter(workflow_id=workflow.pk).exists())
        self.assertFalse(Connection.objects.filter(workflow_id=workflow.pk).exists())
        self.assertFalse(Document.objects.filter(title="wf_parquet_node").exists())
        self.assertFalse(Document.objects.filter(pk=doc.id).exists())

    def test_workflow_delete_removes_graph_document(self):
        """Deleting a workflow must remove its `{name}_graph.json` snapshot."""
        from django.core.files.base import ContentFile
        from node_editor.run_workflow.graph import workflow_graph_document_title

        workflow = Workflow.objects.create(user=self.user, name="My Flow")
        title = workflow_graph_document_title(workflow)
        self.assertEqual(title, "my_flow_graph.json")

        payload = (
            b'{"workflow_id": %d, "workflow_name": "My Flow", "graph": {"nodes": [], "edges": []}}'
            % workflow.id
        )
        Document.objects.create(title=title, file=ContentFile(payload, name=title))
        Document.objects.create(
            title=f"wf_{workflow.id}_graph.json",
            file=ContentFile(payload, name=f"wf_{workflow.id}_graph.json"),
        )

        workflow.delete()

        self.assertFalse(Document.objects.filter(title=title).exists())
        self.assertFalse(Document.objects.filter(title=f"wf_{workflow.id}_graph.json").exists())

    def test_unique_html_id_constraint(self):
        with self.assertRaises(Exception):
            NodeItem.objects.create(
                workflow=self.workflow,
                node=self.node,
                original_name="Duplicate",
                original_id="nid3",
                name="Duplicate Item",
                html_id="item2",  # Duplicate html_id
                type="type3"
            )
