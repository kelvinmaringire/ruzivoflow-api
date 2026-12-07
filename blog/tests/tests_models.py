"""
Model tests for the blog app.

Slugs are the public URLs and are generated in save(), and published_at is
derived from status rather than set by hand - both are easy to break from the
Wagtail admin, where nothing else validates them.
"""
from django.contrib.auth.models import User
from django.db.utils import IntegrityError
from django.test import TestCase
from django.utils import timezone

from blog.models import Category, Post, Tag


class CategorySlugTests(TestCase):
    def test_slug_is_derived_from_the_name(self):
        category = Category.objects.create(name='Data Science')

        self.assertEqual(category.slug, 'data-science')

    def test_a_second_category_with_a_clashing_slug_gets_a_suffix(self):
        first = Category.objects.create(name='Data Science')
        second = Category.objects.create(name='Data  science!')

        self.assertEqual(first.slug, 'data-science')
        self.assertEqual(second.slug, 'data-science-1')

    def test_an_explicit_slug_is_kept(self):
        category = Category.objects.create(name='Data Science', slug='ds')

        self.assertEqual(category.slug, 'ds')

    def test_renaming_does_not_move_the_url(self):
        category = Category.objects.create(name='Data Science')

        category.name = 'Data Engineering'
        category.save()

        self.assertEqual(category.slug, 'data-science')

    def test_names_are_unique(self):
        Category.objects.create(name='Data Science')

        with self.assertRaises(IntegrityError):
            Category.objects.create(name='Data Science')

    def test_str_is_the_name(self):
        self.assertEqual(str(Category.objects.create(name='Data Science')), 'Data Science')

    def test_categories_are_ordered_by_name(self):
        Category.objects.create(name='Zebra')
        Category.objects.create(name='Alpha')

        self.assertEqual([c.name for c in Category.objects.all()], ['Alpha', 'Zebra'])


class TagSlugTests(TestCase):
    def test_slug_is_derived_from_the_name(self):
        self.assertEqual(Tag.objects.create(name='Machine Learning').slug, 'machine-learning')

    def test_a_clashing_slug_gets_a_suffix(self):
        Tag.objects.create(name='Machine Learning')
        second = Tag.objects.create(name='machine learning ')

        self.assertEqual(second.slug, 'machine-learning-1')

    def test_tags_are_ordered_by_name(self):
        Tag.objects.create(name='SQL')
        Tag.objects.create(name='ETL')

        self.assertEqual([t.name for t in Tag.objects.all()], ['ETL', 'SQL'])


class PostSlugTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')

    def make(self, title, **extra):
        return Post.objects.create(
            title=title, author=self.user, content='<p>body</p>', **extra,
        )

    def test_slug_is_derived_from_the_title(self):
        self.assertEqual(self.make('Hello World').slug, 'hello-world')

    def test_two_posts_with_the_same_title_get_distinct_slugs(self):
        first = self.make('Hello World')
        second = self.make('Hello World')
        third = self.make('Hello World')

        self.assertEqual(
            [first.slug, second.slug, third.slug],
            ['hello-world', 'hello-world-1', 'hello-world-2'],
        )

    def test_resaving_a_post_keeps_its_slug(self):
        """The uniqueness loop excludes self, so a plain save() must not renumber."""
        post = self.make('Hello World')

        post.content = '<p>edited</p>'
        post.save()

        self.assertEqual(post.slug, 'hello-world')

    def test_an_explicit_slug_is_kept(self):
        self.assertEqual(self.make('Hello World', slug='custom').slug, 'custom')


class PostPublishingTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')

    def make(self, title='A Post', **extra):
        return Post.objects.create(
            title=title, author=self.user, content='<p>body</p>', **extra,
        )

    def test_a_new_post_is_a_draft(self):
        post = self.make()

        self.assertEqual(post.status, 'draft')
        self.assertIsNone(post.published_at)

    def test_publishing_stamps_published_at(self):
        post = self.make()

        post.status = 'published'
        post.save()

        self.assertIsNotNone(post.published_at)

    def test_republishing_keeps_the_original_publication_date(self):
        post = self.make(status='published')
        first_published = post.published_at

        post.title = 'Edited'
        post.save()

        self.assertEqual(post.published_at, first_published)

    def test_unpublishing_clears_published_at(self):
        post = self.make(status='published')

        post.status = 'draft'
        post.save()

        self.assertIsNone(post.published_at)

    def test_archiving_clears_published_at(self):
        post = self.make(status='published')

        post.status = 'archived'
        post.save()

        self.assertIsNone(post.published_at)

    def test_republishing_after_a_retraction_restamps_the_date(self):
        post = self.make(status='published')
        post.status = 'draft'
        post.save()

        post.status = 'published'
        post.save()

        self.assertIsNotNone(post.published_at)
        self.assertGreaterEqual(timezone.now(), post.published_at)


class PostViewCountTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.post = Post.objects.create(
            title='A Post', author=self.user, content='<p>body</p>', status='published',
        )

    def test_increment_views_counts_up_and_persists(self):
        self.post.increment_views()

        self.post.refresh_from_db()
        self.assertEqual(self.post.views, 1)

    def test_increment_views_does_not_touch_the_publication_date(self):
        """It saves with update_fields=['views'], so nothing else is rewritten."""
        published_at = self.post.published_at

        self.post.increment_views()

        self.post.refresh_from_db()
        self.assertEqual(self.post.published_at, published_at)


class PostRelationTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.category = Category.objects.create(name='Data Science')
        self.post = Post.objects.create(
            title='A Post', author=self.user, content='<p>body</p>', category=self.category,
        )

    def test_deleting_the_category_leaves_the_post_uncategorised(self):
        self.category.delete()

        self.post.refresh_from_db()
        self.assertIsNone(self.post.category)

    def test_deleting_the_author_deletes_their_posts(self):
        self.user.delete()

        self.assertFalse(Post.objects.filter(pk=self.post.pk).exists())

    def test_deleting_a_tag_leaves_the_post(self):
        tag = Tag.objects.create(name='ETL')
        self.post.tags.add(tag)

        tag.delete()

        self.post.refresh_from_db()
        self.assertEqual(self.post.tags.count(), 0)

    def test_posts_are_newest_first(self):
        older = self.post
        newer = Post.objects.create(
            title='Newer', author=self.user, content='<p>body</p>',
        )

        self.assertEqual([p.pk for p in Post.objects.all()], [newer.pk, older.pk])

    def test_str_is_the_title(self):
        self.assertEqual(str(self.post), 'A Post')
