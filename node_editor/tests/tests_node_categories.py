"""
The node library's categories are reference data seeded by migration 0011, not
rows a user creates, so their order and styling are part of the shipped product
and worth pinning down.

Two things can silently regress: the display order (the frontend renders the
categories in whatever order the API hands back - see
`editor-store.js#node_categories_chunk`), and the header colour ramp, which only
looks deliberate while the shades stay consecutive and in the right direction.
"""
from django.test import TestCase
from rest_framework.test import APIClient

from node_editor.models import NodeCategory


EXPECTED_LAYOUT = [
    ("Data", "bg-blue-grey-6"),
    ("Visualization", "bg-blue-grey-7"),
    ("Machine Learning", "bg-blue-grey-8"),
    ("Text AI", "bg-blue-grey-9"),
    ("Miscellaneous", "bg-blue-grey-10"),
]


class SeededCategoryTests(TestCase):
    def test_the_seeded_categories_are_in_the_intended_order(self):
        self.assertEqual(
            [c.name for c in NodeCategory.objects.all()],
            [name for name, _ in EXPECTED_LAYOUT],
        )

    def test_text_ai_sits_between_machine_learning_and_miscellaneous(self):
        names = [c.name for c in NodeCategory.objects.all()]

        self.assertLess(names.index("Machine Learning"), names.index("Text AI"))
        self.assertLess(names.index("Text AI"), names.index("Miscellaneous"))

    def test_order_is_what_decides_position_rather_than_insertion_order(self):
        """A category added later must still be placeable anywhere."""
        NodeCategory.objects.create(name="Zzz", icon="star", order=35)

        names = [c.name for c in NodeCategory.objects.all()]

        self.assertEqual(names.index("Zzz"), names.index("Text AI") - 1)

    def test_categories_are_spaced_to_leave_room_for_insertions(self):
        orders = [c.order for c in NodeCategory.objects.all()]

        self.assertEqual(orders, sorted(orders))
        gaps = [b - a for a, b in zip(orders, orders[1:])]
        self.assertTrue(all(gap > 1 for gap in gaps), orders)

    def test_text_ai_does_not_reuse_the_machine_learning_icon(self):
        """`psychology` already means Machine Learning in this list."""
        icons = {c.name: c.icon for c in NodeCategory.objects.all()}

        self.assertEqual(icons["Text AI"], "text_format")
        self.assertNotEqual(icons["Text AI"], icons["Machine Learning"])


class HeaderColourRampTests(TestCase):
    """The headers are a gradient down Quasar's blue-grey scale. Shades 11-14
    are not darker than 10 - they restart at the light end of the palette - so
    the ramp has to stay inside 1-10 to keep reading as a gradient."""

    def test_headers_darken_by_exactly_one_shade_per_category(self):
        shades = [
            int(c.header_class.rsplit('-', 1)[1])
            for c in NodeCategory.objects.all()
        ]

        self.assertEqual(shades, list(range(shades[0], shades[0] + len(shades))))

    def test_the_ramp_stays_within_the_shades_that_actually_get_darker(self):
        for category in NodeCategory.objects.all():
            with self.subTest(category=category.name):
                shade = int(category.header_class.rsplit('-', 1)[1])
                self.assertGreaterEqual(shade, 1)
                self.assertLessEqual(shade, 10)

    def test_every_category_has_its_own_shade(self):
        classes = [c.header_class for c in NodeCategory.objects.all()]

        self.assertEqual(len(classes), len(set(classes)))


class CategoryApiTests(TestCase):
    """The frontend does no sorting of its own, so the endpoint has to emit the
    categories already in display order."""

    # The route is unnamed in node_editor/urls.py, so it is spelled out here.
    url = '/api/node_editor/node_category/'

    def setUp(self):
        self.client = APIClient()

    def test_the_endpoint_returns_categories_in_display_order(self):
        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [c['name'] for c in response.data],
            [name for name, _ in EXPECTED_LAYOUT],
        )

    def test_order_is_exposed_so_the_admin_can_be_checked_against_the_ui(self):
        response = self.client.get(self.url)

        self.assertIn('order', response.data[0])
