"""
Tests for /api/content_api/images/ and /api/content_api/collections/.

Images follow the same own-or-shared visibility rule as documents.
Collections deliberately do not: the tree has no per-user owner, so the views
only require a login - which makes what a logged-in user can do to the tree
worth stating explicitly.
"""
import tempfile
from unittest import mock

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings

from rest_framework import status
from rest_framework.test import APITestCase

from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file
from wagtail.models import Collection


IMAGES_URL = '/api/content_api/images/'
COLLECTIONS_URL = '/api/content_api/collections/'

MEDIA_ROOT = tempfile.mkdtemp()


def image_upload(name='chart.png'):
    """A POST-able copy of Wagtail's test image (its own helper hands back a
    file already read to the end, which DRF rejects as empty)."""
    source = get_test_image_file(filename=name)
    source.seek(0)
    return SimpleUploadedFile(name, source.read(), content_type='image/png')


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class ContentTestCase(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='owner', password='pass12345')
        self.other = User.objects.create_user(username='stranger', password='pass12345')

        root = Collection.get_first_root_node()
        self.shared = root.add_child(name='Ruzivoflow Data')
        self.editor = root.add_child(name='Editor')

        patcher = mock.patch(
            'content_api.views.RUZIVOFLOW_DATA_COLLECTION_ID', self.shared.pk,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.client.force_authenticate(user=self.user)

    def make_image(self, title, uploader, collection=None):
        return Image.objects.create(
            title=title,
            file=get_test_image_file(filename=f'{title}.png'),
            collection=collection or self.editor,
            uploaded_by_user=uploader,
        )


class ImageVisibilityTests(ContentTestCase):
    def test_listing_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.get(IMAGES_URL)

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_the_list_shows_your_own_uploads(self):
        self.make_image('mine', self.user)

        response = self.client.get(IMAGES_URL)

        self.assertEqual([row['title'] for row in response.data], ['mine'])

    def test_another_users_images_are_invisible(self):
        self.make_image('theirs', self.other)

        response = self.client.get(IMAGES_URL)

        self.assertEqual(response.data, [])

    def test_the_shared_collection_is_visible_to_everyone(self):
        self.make_image('sample', self.other, collection=self.shared)

        response = self.client.get(IMAGES_URL)

        self.assertEqual([row['title'] for row in response.data], ['sample'])

    def test_the_payload_carries_an_absolute_file_url(self):
        self.make_image('mine', self.user)

        response = self.client.get(IMAGES_URL)

        self.assertTrue(response.data[0]['file_url'].startswith('http://'))

    def test_another_users_image_is_a_404(self):
        theirs = self.make_image('theirs', self.other)

        response = self.client.get(f'{IMAGES_URL}{theirs.pk}/')

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_you_can_delete_your_own_image(self):
        mine = self.make_image('mine', self.user)

        response = self.client.delete(f'{IMAGES_URL}{mine.pk}/')

        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(Image.objects.filter(pk=mine.pk).exists())

    def test_you_cannot_delete_another_users_image(self):
        theirs = self.make_image('theirs', self.other)

        response = self.client.delete(f'{IMAGES_URL}{theirs.pk}/')

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertTrue(Image.objects.filter(pk=theirs.pk).exists())


class ImageUploadTests(ContentTestCase):
    def test_an_upload_records_the_caller_as_the_uploader(self):
        response = self.client.post(
            IMAGES_URL,
            {'title': 'chart', 'file': image_upload(), 'collection': self.editor.pk},
            format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(Image.objects.get(title='chart').uploaded_by_user, self.user)

    def test_an_uploaded_image_is_immediately_visible_to_its_owner(self):
        self.client.post(
            IMAGES_URL,
            {'title': 'chart', 'file': image_upload()},
            format='multipart',
        )

        response = self.client.get(IMAGES_URL)

        self.assertEqual([row['title'] for row in response.data], ['chart'])

    def test_uploading_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.post(
            IMAGES_URL,
            {'title': 'chart', 'file': image_upload()},
            format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)


class CollectionViewTests(ContentTestCase):
    def test_listing_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.get(COLLECTIONS_URL)

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_every_collection_is_listed_to_any_signed_in_user(self):
        """The tree is shared taxonomy, not per-user data."""
        response = self.client.get(COLLECTIONS_URL)

        names = [row['name'] for row in response.data]
        self.assertIn('Ruzivoflow Data', names)
        self.assertIn('Editor', names)

    def test_a_collection_can_be_read_by_id(self):
        response = self.client.get(f'{COLLECTIONS_URL}{self.editor.pk}/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['name'], 'Editor')

    def test_anonymous_callers_cannot_change_the_tree(self):
        self.client.force_authenticate(user=None)

        response = self.client.delete(f'{COLLECTIONS_URL}{self.editor.pk}/')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertTrue(Collection.objects.filter(pk=self.editor.pk).exists())

    def test_any_signed_in_user_can_rename_any_collection(self):
        """Documents the current rule: there is no owner on a collection, so
        login is the only check."""
        self.client.force_authenticate(user=self.other)

        response = self.client.patch(
            f'{COLLECTIONS_URL}{self.editor.pk}/', {'name': 'Renamed'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.editor.refresh_from_db()
        self.assertEqual(self.editor.name, 'Renamed')

    def test_deleting_a_collection_takes_every_document_in_it(self):
        """The blast radius of the rule above: Wagtail cascades collection
        membership, so one DELETE by any signed-in user removes everybody's
        files in that collection."""
        document = Document(
            title='sample',
            file=get_test_image_file(filename='sample.png'),
            collection=self.shared,
            uploaded_by_user=self.user,
        )
        document.save()
        self.client.force_authenticate(user=self.other)

        response = self.client.delete(f'{COLLECTIONS_URL}{self.shared.pk}/')

        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(Document.objects.filter(pk=document.pk).exists())
