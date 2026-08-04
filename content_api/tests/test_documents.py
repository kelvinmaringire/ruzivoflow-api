"""
Tests for /api/content_api/documents/.

Two things carry the weight here: the visibility rule (you see your own
uploads plus the shared "Ruzivoflow Data" collection, and nothing else), and
the multi-file upload path, which hand-rolls its own create() and has four
distinct outcomes depending on how many files fail.

The shared-collection id is patched onto a collection created per test rather
than relying on the literal 4 existing in the test database - the carve-out is
what matters, not the number.
"""
import tempfile
from unittest import mock

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings

from rest_framework import status
from rest_framework.test import APITestCase

from wagtail.documents.models import Document
from wagtail.models import Collection


DOCUMENTS_URL = '/api/content_api/documents/'

MEDIA_ROOT = tempfile.mkdtemp()

# Document.file is a FileField with the default 100-character limit, so this is
# a genuine serializer-level failure - no mocking needed to fail one upload.
OVERLONG_FILENAME = f'{"x" * 120}.csv'


def upload(name='data.csv', content=b'a,b\n1,2\n'):
    return SimpleUploadedFile(name, content, content_type='text/csv')


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class DocumentTestCase(APITestCase):
    """Shared setup: two users, a private collection and the shared one."""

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

    def make_document(self, title, uploader, collection=None):
        document = Document(
            title=title,
            file=upload(f'{title}.csv'),
            collection=collection or self.editor,
            uploaded_by_user=uploader,
        )
        document.save()
        return document


class DocumentVisibilityTests(DocumentTestCase):
    def test_listing_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.get(DOCUMENTS_URL)

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_the_list_shows_your_own_uploads(self):
        self.make_document('mine', self.user)

        response = self.client.get(DOCUMENTS_URL)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual([row['title'] for row in response.data], ['mine'])

    def test_another_users_uploads_are_invisible(self):
        self.make_document('theirs', self.other)

        response = self.client.get(DOCUMENTS_URL)

        self.assertEqual(response.data, [])

    def test_the_shared_collection_is_visible_to_everyone(self):
        """Sample datasets live there, so every account can read them."""
        self.make_document('sample', self.other, collection=self.shared)

        response = self.client.get(DOCUMENTS_URL)

        self.assertEqual([row['title'] for row in response.data], ['sample'])

    def test_the_list_mixes_your_uploads_with_the_shared_ones(self):
        self.make_document('mine', self.user)
        self.make_document('sample', self.other, collection=self.shared)
        self.make_document('theirs', self.other)

        response = self.client.get(DOCUMENTS_URL)

        self.assertCountEqual([row['title'] for row in response.data], ['mine', 'sample'])

    def test_an_ownerless_document_outside_the_shared_collection_stays_hidden(self):
        """Files uploaded through the Wagtail admin can have no uploader at all."""
        self.make_document('orphan', None)

        response = self.client.get(DOCUMENTS_URL)

        self.assertEqual(response.data, [])

    def test_the_payload_carries_an_absolute_file_url(self):
        self.make_document('mine', self.user)

        response = self.client.get(DOCUMENTS_URL)

        self.assertTrue(response.data[0]['file_url'].startswith('http://'))

    def test_tags_are_stripped_from_the_payload(self):
        """The serializer pops `tags`; the SPA never uses them and they cost a join."""
        self.make_document('mine', self.user)

        response = self.client.get(DOCUMENTS_URL)

        self.assertNotIn('tags', response.data[0])


class DocumentUploadTests(DocumentTestCase):
    def test_uploading_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.post(
            DOCUMENTS_URL, {'file': upload()}, format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertEqual(Document.objects.count(), 0)

    def test_a_single_upload_returns_the_created_document(self):
        response = self.client.post(
            DOCUMENTS_URL,
            {'file': upload('sales.csv'), 'collection': self.editor.pk},
            format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data['title'], 'sales')
        self.assertEqual(Document.objects.count(), 1)

    def test_the_title_comes_from_the_filename_without_its_extension(self):
        self.client.post(
            DOCUMENTS_URL, {'file': upload('quarterly report.csv')}, format='multipart',
        )

        self.assertEqual(Document.objects.get().title, 'quarterly report')

    def test_the_uploader_is_recorded_from_the_request(self):
        self.client.post(DOCUMENTS_URL, {'file': upload()}, format='multipart')

        self.assertEqual(Document.objects.get().uploaded_by_user, self.user)

    def test_a_supplied_title_or_uploader_is_ignored(self):
        """Both are read-only, so the filename and the caller always win."""
        self.client.post(
            DOCUMENTS_URL,
            {'file': upload('real.csv'), 'title': 'spoofed', 'uploaded_by_user': self.other.pk},
            format='multipart',
        )

        document = Document.objects.get()
        self.assertEqual(document.title, 'real')
        self.assertEqual(document.uploaded_by_user, self.user)

    def test_file_size_and_hash_are_computed_on_save(self):
        payload = b'a,b\n1,2\n'

        self.client.post(
            DOCUMENTS_URL, {'file': upload('data.csv', payload)}, format='multipart',
        )

        document = Document.objects.get()
        self.assertEqual(document.file_size, len(payload))
        self.assertTrue(document.file_hash)

    def test_a_request_with_no_file_is_rejected(self):
        response = self.client.post(DOCUMENTS_URL, {}, format='multipart')

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data['detail'], 'No file provided.')

    def test_the_document_lands_in_the_requested_collection(self):
        self.client.post(
            DOCUMENTS_URL,
            {'file': upload(), 'collection': self.shared.pk},
            format='multipart',
        )

        self.assertEqual(Document.objects.get().collection, self.shared)

    def test_several_files_are_created_in_one_request(self):
        response = self.client.post(
            DOCUMENTS_URL,
            {'file': [upload('one.csv'), upload('two.csv'), upload('three.csv')]},
            format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(len(response.data), 3)
        self.assertCountEqual(
            [d.title for d in Document.objects.all()], ['one', 'two', 'three'],
        )

    def test_every_file_of_a_batch_shares_the_requested_collection(self):
        self.client.post(
            DOCUMENTS_URL,
            {'file': [upload('one.csv'), upload('two.csv')], 'collection': self.shared.pk},
            format='multipart',
        )

        self.assertEqual(
            {d.collection_id for d in Document.objects.all()}, {self.shared.pk},
        )

    def test_a_partly_failed_batch_keeps_the_good_files_and_reports_the_rest(self):
        response = self.client.post(
            DOCUMENTS_URL,
            {'file': [upload('good.csv'), upload(OVERLONG_FILENAME)]},
            format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(len(response.data['created']), 1)
        self.assertEqual(response.data['created'][0]['title'], 'good')
        self.assertEqual(response.data['errors'][0]['file'], OVERLONG_FILENAME)
        self.assertIn('file', response.data['errors'][0]['errors'])
        self.assertEqual(Document.objects.count(), 1)

    def test_a_batch_where_everything_fails_is_a_400(self):
        response = self.client.post(
            DOCUMENTS_URL,
            {'file': [upload(OVERLONG_FILENAME), upload(f'2{OVERLONG_FILENAME}')]},
            format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data['detail'], 'All uploads failed.')
        self.assertEqual(len(response.data['errors']), 2)
        self.assertEqual(Document.objects.count(), 0)

    def test_a_single_invalid_upload_is_a_400_with_field_errors(self):
        """One file takes the plain serializer path, so DRF's own error shape
        comes back instead of the batch `{detail, errors}` envelope."""
        response = self.client.post(
            DOCUMENTS_URL, {'file': upload(OVERLONG_FILENAME)}, format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('file', response.data)

    def test_the_documents_extension_allowlist_is_not_enforced_here(self):
        """Pinned, not endorsed: WAGTAILDOCS_EXTENSIONS (settings/base.py) only
        guards Wagtail's own admin form. Document.file carries no validators, so
        this API accepts any extension - including ones that are dangerous when
        served back from the app's own origin."""
        response = self.client.post(
            DOCUMENTS_URL, {'file': upload('payload.svg', b'<svg onload="x"/>')}, format='multipart',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(Document.objects.get().title, 'payload')


class DocumentDetailTests(DocumentTestCase):
    def setUp(self):
        super().setUp()
        self.mine = self.make_document('mine', self.user)
        self.theirs = self.make_document('theirs', self.other)
        self.sample = self.make_document('sample', self.other, collection=self.shared)

    def url(self, document):
        return f'{DOCUMENTS_URL}{document.pk}/'

    def test_you_can_read_your_own_document(self):
        response = self.client.get(self.url(self.mine))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['title'], 'mine')

    def test_another_users_document_is_a_404(self):
        response = self.client.get(self.url(self.theirs))

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_you_cannot_delete_another_users_document(self):
        response = self.client.delete(self.url(self.theirs))

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertTrue(Document.objects.filter(pk=self.theirs.pk).exists())

    def test_you_can_delete_your_own_document(self):
        response = self.client.delete(self.url(self.mine))

        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(Document.objects.filter(pk=self.mine.pk).exists())

    def test_the_title_cannot_be_renamed_through_the_api(self):
        response = self.client.patch(
            self.url(self.mine), {'title': 'renamed'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.mine.refresh_from_db()
        self.assertEqual(self.mine.title, 'mine')

    def test_a_document_can_be_moved_between_collections(self):
        response = self.client.patch(
            self.url(self.mine), {'collection': self.shared.pk}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.mine.refresh_from_db()
        self.assertEqual(self.mine.collection, self.shared)

    def test_anyone_can_delete_a_shared_sample_dataset(self):
        """Documents the current rule rather than endorsing it: read access to
        the shared collection is granted through the same queryset that guards
        writes, so any signed-in user can delete the shared samples for
        everybody."""
        response = self.client.delete(self.url(self.sample))

        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(Document.objects.filter(pk=self.sample.pk).exists())
