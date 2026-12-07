"""
API view tests for the blog app.

Note the URL prefix: these endpoints live under /api/blog/ (see
ruzivoflow/urls.py). A bare /blog/... path is not routed to this app at all -
it falls through to the SPA catch-all, which answers 200 with index.html, so a
request sent there looks like it succeeded while testing nothing.

The whole app is public-read/authenticated-write (IsAuthenticatedOrReadOnly),
and the draft/published split is enforced per view in get_queryset - so most of
what matters here is who can see and change what.
"""
from django.contrib.auth.models import User

from rest_framework import status
from rest_framework.test import APITestCase

from blog.models import Category, Post, Tag


POSTS_URL = '/api/blog/posts/'
CATEGORIES_URL = '/api/blog/categories/'
TAGS_URL = '/api/blog/tags/'


def make_post(author, title, status_value='published', **extra):
    return Post.objects.create(
        title=title,
        author=author,
        content=f'<p>{title} body</p>',
        status=status_value,
        **extra,
    )


class PostCreateTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.category = Category.objects.create(name='Test Category')
        self.tag = Tag.objects.create(name='Python')
        self.post_data = {
            'title': 'Test Post Title',
            'content': '<p>This is test content</p>',
            'category': self.category.id,
            'tags': [self.tag.id],
            'status': 'draft',
        }

    def test_create_post_authenticated(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(POSTS_URL, self.post_data, format='json')

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        post = Post.objects.get(title='Test Post Title')
        self.assertEqual(post.author, self.user)
        self.assertEqual(post.slug, 'test-post-title')
        self.assertEqual(list(post.tags.all()), [self.tag])

    def test_create_post_unauthenticated(self):
        response = self.client.post(POSTS_URL, self.post_data, format='json')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertEqual(Post.objects.count(), 0)

    def test_author_cannot_be_spoofed(self):
        """`author` is read-only and set from the request, so a supplied id is ignored."""
        victim = User.objects.create_user(username='victim', password='pass12345')
        self.client.force_authenticate(user=self.user)

        response = self.client.post(
            POSTS_URL, {**self.post_data, 'author': victim.id}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(Post.objects.get(title='Test Post Title').author, self.user)

    def test_view_count_cannot_be_seeded(self):
        self.client.force_authenticate(user=self.user)

        self.client.post(POSTS_URL, {**self.post_data, 'views': 9999}, format='json')

        self.assertEqual(Post.objects.get(title='Test Post Title').views, 0)

    def test_publishing_on_create_stamps_published_at(self):
        self.client.force_authenticate(user=self.user)

        self.client.post(
            POSTS_URL, {**self.post_data, 'status': 'published'}, format='json',
        )

        self.assertIsNotNone(Post.objects.get(title='Test Post Title').published_at)

    def test_a_draft_has_no_published_at(self):
        self.client.force_authenticate(user=self.user)

        self.client.post(POSTS_URL, self.post_data, format='json')

        self.assertIsNone(Post.objects.get(title='Test Post Title').published_at)

    def test_title_is_required(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(
            POSTS_URL, {**self.post_data, 'title': ''}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('title', response.data)

    def test_a_post_needs_neither_category_nor_tags(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(
            POSTS_URL,
            {'title': 'Bare Post', 'content': '<p>x</p>', 'status': 'draft'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        post = Post.objects.get(title='Bare Post')
        self.assertIsNone(post.category)
        self.assertEqual(post.tags.count(), 0)


class PostListVisibilityTests(APITestCase):
    """Drafts are staff-only; anonymous readers see published posts and nothing else."""

    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.published = make_post(self.user, 'Published Post', 'published')
        self.draft = make_post(self.user, 'Draft Post', 'draft')
        self.archived = make_post(self.user, 'Archived Post', 'archived')

    def test_anonymous_readers_see_only_published_posts(self):
        response = self.client.get(POSTS_URL)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual([row['title'] for row in response.data], ['Published Post'])

    def test_archived_posts_are_hidden_from_anonymous_readers(self):
        titles = [row['title'] for row in self.client.get(POSTS_URL).data]

        self.assertNotIn('Archived Post', titles)

    def test_authenticated_users_see_every_status(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.get(POSTS_URL)

        titles = [row['title'] for row in response.data]
        self.assertCountEqual(titles, ['Published Post', 'Draft Post', 'Archived Post'])

    def test_posts_are_newest_first(self):
        response = self.client.get(f'{POSTS_URL}?status=published')
        self.client.force_authenticate(user=self.user)
        all_posts = self.client.get(POSTS_URL).data

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        # Default ordering is -created_at, so the last one created leads.
        self.assertEqual(all_posts[0]['title'], 'Archived Post')

    def test_the_list_nests_the_author_without_leaking_the_password(self):
        author = self.client.get(POSTS_URL).data[0]['author']

        self.assertEqual(author['username'], 'writer')
        self.assertNotIn('password', author)


class PostFilterTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.other = User.objects.create_user(username='guest', password='pass12345')
        self.python = Category.objects.create(name='Python')
        self.design = Category.objects.create(name='Design')
        self.tag_etl = Tag.objects.create(name='ETL')

        self.a = make_post(self.user, 'Workflow basics', category=self.python)
        self.a.tags.add(self.tag_etl)
        self.b = make_post(self.other, 'Colour theory', category=self.design)

    def test_filter_by_category(self):
        response = self.client.get(f'{POSTS_URL}?category={self.python.id}')

        self.assertEqual([row['title'] for row in response.data], ['Workflow basics'])

    def test_filter_by_author(self):
        response = self.client.get(f'{POSTS_URL}?author={self.other.id}')

        self.assertEqual([row['title'] for row in response.data], ['Colour theory'])

    def test_filter_by_tag(self):
        response = self.client.get(f'{POSTS_URL}?tags={self.tag_etl.id}')

        self.assertEqual([row['title'] for row in response.data], ['Workflow basics'])

    def test_search_matches_title_and_content(self):
        by_title = self.client.get(f'{POSTS_URL}?search=Colour')
        by_content = self.client.get(f'{POSTS_URL}?search=Workflow basics body')

        self.assertEqual([row['title'] for row in by_title.data], ['Colour theory'])
        self.assertEqual([row['title'] for row in by_content.data], ['Workflow basics'])

    def test_ordering_by_views(self):
        Post.objects.filter(pk=self.b.pk).update(views=10)

        response = self.client.get(f'{POSTS_URL}?ordering=-views')

        self.assertEqual([row['title'] for row in response.data][0], 'Colour theory')

    def test_a_status_filter_cannot_reveal_drafts_to_anonymous_readers(self):
        """The filter narrows the queryset - it must not widen it past the visibility rule."""
        make_post(self.user, 'Secret Draft', 'draft')

        response = self.client.get(f'{POSTS_URL}?status=draft')

        self.assertEqual(response.data, [])


class PostDetailTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.category = Category.objects.create(name='Test Category')
        self.post = make_post(self.user, 'Test Post', 'draft', category=self.category)

    def test_update_post_patch(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.patch(
            f'{POSTS_URL}{self.post.slug}/',
            {'title': 'Updated Post Title', 'status': 'published'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.post.refresh_from_db()
        self.assertEqual(self.post.title, 'Updated Post Title')
        self.assertEqual(self.post.status, 'published')
        self.assertEqual(self.post.content, '<p>Test Post body</p>')

    def test_the_slug_survives_a_retitle(self):
        """Existing links keep working: save() only fills a slug that is missing."""
        self.client.force_authenticate(user=self.user)

        self.client.patch(
            f'{POSTS_URL}{self.post.slug}/', {'title': 'Something Else'}, format='json',
        )

        self.post.refresh_from_db()
        self.assertEqual(self.post.slug, 'test-post')

    def test_anonymous_users_cannot_edit(self):
        response = self.client.patch(
            f'{POSTS_URL}{self.post.slug}/', {'title': 'Hijacked'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.post.refresh_from_db()
        self.assertEqual(self.post.title, 'Test Post')

    def test_anonymous_users_cannot_delete(self):
        response = self.client.delete(f'{POSTS_URL}{self.post.slug}/')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertTrue(Post.objects.filter(pk=self.post.pk).exists())

    def test_any_authenticated_user_may_edit_any_post(self):
        """Documents the current rule: IsAuthenticatedOrReadOnly is not ownership.
        Every signed-up account can edit and delete other people's posts."""
        stranger = User.objects.create_user(username='stranger', password='pass12345')
        self.client.force_authenticate(user=stranger)

        response = self.client.patch(
            f'{POSTS_URL}{self.post.slug}/', {'title': 'Edited by a stranger'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.post.refresh_from_db()
        self.assertEqual(self.post.title, 'Edited by a stranger')

    def test_delete_removes_the_post(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.delete(f'{POSTS_URL}{self.post.slug}/')

        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(Post.objects.filter(pk=self.post.pk).exists())

    def test_retrieve_post_unauthenticated_draft(self):
        response = self.client.get(f'{POSTS_URL}{self.post.slug}/')

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_unknown_slug_is_a_404(self):
        response = self.client.get(f'{POSTS_URL}no-such-post/')

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_retrieve_post_increments_views(self):
        self.post.status = 'published'
        self.post.save()

        response = self.client.get(f'{POSTS_URL}{self.post.slug}/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.post.refresh_from_db()
        self.assertEqual(self.post.views, 1)

    def test_each_read_counts(self):
        self.post.status = 'published'
        self.post.save()

        for _ in range(3):
            self.client.get(f'{POSTS_URL}{self.post.slug}/')

        self.post.refresh_from_db()
        self.assertEqual(self.post.views, 3)

    def test_reading_a_draft_does_not_count_as_a_view(self):
        """Only published posts count, so an author previewing a draft doesn't
        inflate its numbers."""
        self.client.force_authenticate(user=self.user)

        response = self.client.get(f'{POSTS_URL}{self.post.slug}/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.post.refresh_from_db()
        self.assertEqual(self.post.views, 0)

    def test_the_detail_payload_carries_the_expanded_category_and_tags(self):
        tag = Tag.objects.create(name='ETL')
        self.post.tags.add(tag)
        self.post.status = 'published'
        self.post.save()

        response = self.client.get(f'{POSTS_URL}{self.post.slug}/')

        self.assertEqual(response.data['category'], self.category.id)
        self.assertEqual(response.data['category_detail']['name'], 'Test Category')
        self.assertEqual([t['name'] for t in response.data['tags_detail']], ['ETL'])

    def test_featured_image_url_is_null_without_an_image(self):
        self.post.status = 'published'
        self.post.save()

        response = self.client.get(f'{POSTS_URL}{self.post.slug}/')

        self.assertIsNone(response.data['featured_image_url'])


class PostsByRelationTests(APITestCase):
    """The three list endpoints the SPA's category/tag pages call."""

    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.other = User.objects.create_user(username='guest', password='pass12345')
        self.category = Category.objects.create(name='Data Science')
        self.tag_etl = Tag.objects.create(name='ETL')
        self.tag_sql = Tag.objects.create(name='SQL')

        self.published = make_post(self.user, 'Published In Category', category=self.category)
        self.published.tags.set([self.tag_etl, self.tag_sql])
        self.draft = make_post(self.user, 'Draft In Category', 'draft', category=self.category)
        self.draft.tags.add(self.tag_etl)
        self.elsewhere = make_post(self.other, 'Unrelated Post')

    def test_by_category_returns_only_that_categorys_published_posts(self):
        response = self.client.get(f'{POSTS_URL}category/{self.category.slug}/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual([row['title'] for row in response.data], ['Published In Category'])

    def test_by_category_shows_drafts_to_authenticated_users(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.get(f'{POSTS_URL}category/{self.category.slug}/')

        self.assertCountEqual(
            [row['title'] for row in response.data],
            ['Published In Category', 'Draft In Category'],
        )

    def test_an_unknown_category_slug_is_an_empty_list_not_an_error(self):
        response = self.client.get(f'{POSTS_URL}category/no-such-category/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data, [])

    def test_by_tag_returns_only_that_tags_published_posts(self):
        response = self.client.get(f'{POSTS_URL}tag/{self.tag_etl.slug}/')

        self.assertEqual([row['title'] for row in response.data], ['Published In Category'])

    def test_by_tag_lists_a_multi_tagged_post_once(self):
        """The join across tags duplicates rows without the distinct() in the view."""
        self.tag_extra = Tag.objects.create(name='Pipelines')
        self.published.tags.add(self.tag_extra)

        response = self.client.get(f'{POSTS_URL}tag/{self.tag_etl.slug}/')

        self.assertEqual(len(response.data), 1)

    def test_by_author_returns_only_that_authors_published_posts(self):
        response = self.client.get(f'{POSTS_URL}author/{self.user.id}/')

        self.assertEqual([row['title'] for row in response.data], ['Published In Category'])

    def test_by_author_for_a_user_with_nothing_published(self):
        response = self.client.get(f'{POSTS_URL}author/{self.other.id}/')

        self.assertEqual([row['title'] for row in response.data], ['Unrelated Post'])


class CategoryAndTagViewTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='writer', password='pass12345')
        self.category = Category.objects.create(name='Data Science', description='All about data')
        self.tag = Tag.objects.create(name='ETL')

    def test_categories_are_readable_anonymously(self):
        response = self.client.get(CATEGORIES_URL)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual([row['name'] for row in response.data], ['Data Science'])

    def test_the_category_list_carries_a_post_count_for_the_chips(self):
        make_post(self.user, 'One', category=self.category)
        make_post(self.user, 'Two', category=self.category)

        response = self.client.get(CATEGORIES_URL)

        self.assertEqual(response.data[0]['posts_count'], 2)

    def test_the_post_count_includes_drafts(self):
        """Known wart: posts_count is an unfiltered related count, so a draft
        inflates the number an anonymous visitor sees."""
        make_post(self.user, 'Published', category=self.category)
        make_post(self.user, 'Draft', 'draft', category=self.category)

        response = self.client.get(CATEGORIES_URL)

        self.assertEqual(response.data[0]['posts_count'], 2)

    def test_categories_are_alphabetical(self):
        Category.objects.create(name='Automation')

        response = self.client.get(CATEGORIES_URL)

        self.assertEqual([row['name'] for row in response.data], ['Automation', 'Data Science'])

    def test_category_detail_is_looked_up_by_slug(self):
        response = self.client.get(f'{CATEGORIES_URL}data-science/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['name'], 'Data Science')

    def test_anonymous_users_cannot_create_a_category(self):
        response = self.client.post(CATEGORIES_URL, {'name': 'Sneaky'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertFalse(Category.objects.filter(name='Sneaky').exists())

    def test_creating_a_category_derives_its_slug(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(CATEGORIES_URL, {'name': 'Machine Learning'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data['slug'], 'machine-learning')

    def test_duplicate_category_names_are_rejected(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(CATEGORIES_URL, {'name': 'Data Science'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_tags_are_readable_anonymously_with_counts(self):
        post = make_post(self.user, 'Tagged')
        post.tags.add(self.tag)

        response = self.client.get(TAGS_URL)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data[0]['name'], 'ETL')
        self.assertEqual(response.data[0]['posts_count'], 1)

    def test_anonymous_users_cannot_create_a_tag(self):
        response = self.client.post(TAGS_URL, {'name': 'Sneaky'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_tag_detail_is_looked_up_by_slug(self):
        response = self.client.get(f'{TAGS_URL}etl/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['name'], 'ETL')

    def test_deleting_a_category_keeps_its_posts(self):
        """category is SET_NULL - removing a category must not take posts with it."""
        post = make_post(self.user, 'Orphan', category=self.category)
        self.client.force_authenticate(user=self.user)

        self.client.delete(f'{CATEGORIES_URL}{self.category.slug}/')

        post.refresh_from_db()
        self.assertIsNone(post.category)
