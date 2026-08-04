"""
Serializer tests for the parts of the home payload that test_serializers.py
does not reach: the desktop-download section and the legal block.

The download section is how a new desktop build ships - an editor uploads an
installer to the document library and re-picks it here, and the site reads the
file name and size straight off that document. So the interesting cases are
the ones where the document is missing, unset, or replaced by a plain URL.
"""
import tempfile

from django.test import TestCase, override_settings

from wagtail.blocks.stream_block import StreamValue
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from home.models import HomePage
from home.serializers import (
    DownloadField,
    LegalBlockField,
    _human_size,
    document_payload,
    image_payload,
)


MEDIA_ROOT = tempfile.mkdtemp()


class HumanSizeTests(TestCase):
    def test_bytes_are_reported_whole(self):
        self.assertEqual(_human_size(500), '500 bytes')

    def test_the_unit_steps_up_at_1024(self):
        self.assertEqual(_human_size(1023), '1023 bytes')
        self.assertEqual(_human_size(1024), '1.0 KB')

    def test_kilobytes_carry_one_decimal(self):
        self.assertEqual(_human_size(1536), '1.5 KB')

    def test_an_installer_sized_file_reads_in_megabytes(self):
        self.assertEqual(_human_size(94 * 1024 * 1024), '94.0 MB')

    def test_gigabytes_are_the_last_step_up(self):
        self.assertEqual(_human_size(3 * 1024 ** 3), '3.0 GB')

    def test_anything_larger_stays_in_gigabytes(self):
        self.assertEqual(_human_size(2048 * 1024 ** 3), '2048.0 GB')

    def test_nothing_to_report_is_an_empty_string(self):
        self.assertEqual(_human_size(0), '')
        self.assertEqual(_human_size(None), '')


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class DocumentPayloadTests(TestCase):
    def setUp(self):
        self.document = Document.objects.create(
            title='Ruzivoflow Setup',
            file=get_test_image_file(filename='ruzivoflow-setup.exe'),
        )

    def test_an_unset_document_is_reported_as_none(self):
        self.assertIsNone(document_payload(None, None))

    def test_the_payload_carries_the_link_name_and_size(self):
        data = document_payload(self.document, None)

        self.assertEqual(data['url'], self.document.url)
        self.assertEqual(data['filename'], self.document.filename)
        self.assertGreater(data['size'], 0)
        self.assertTrue(data['sizeLabel'])

    def test_a_file_missing_from_storage_still_yields_a_link(self):
        """A broken storage path must not 500 the whole landing page."""
        self.document.file.name = 'documents/gone.exe'
        self.document.save()

        data = document_payload(self.document, None)

        self.assertEqual(data['size'], 0)
        self.assertEqual(data['sizeLabel'], '')
        self.assertTrue(data['url'])


class ImagePayloadTests(TestCase):
    def setUp(self):
        self.image = Image.objects.create(
            title='Art', file=get_test_image_file(filename='hero-art.png'),
        )

    def test_an_unset_image_is_reported_as_none(self):
        self.assertIsNone(image_payload(None, None))

    def test_without_a_request_the_url_stays_relative(self):
        data = image_payload(self.image, None)

        self.assertEqual(data['image'], self.image.file.url)
        self.assertTrue(data['name'].startswith('hero-art'))

    def test_the_name_drops_the_directory_and_extension(self):
        data = image_payload(self.image, None)

        self.assertNotIn('/', data['name'])
        self.assertNotIn('.png', data['name'])


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class DownloadFieldTests(TestCase):
    def setUp(self):
        self.page = HomePage(title='Home', slug='home-download')
        self.image = Image.objects.create(
            title='Art', file=get_test_image_file(filename='download-art.png'),
        )

    def serialize(self, value):
        field = DownloadField()
        field._context = {'request': None}
        return field.to_representation(
            StreamValue(
                self.page.download.stream_block,
                [{'type': 'section', 'value': value}],
                True,
            )
        )

    def make_installer(self):
        return Document.objects.create(
            title='Ruzivoflow Setup',
            file=get_test_image_file(filename='ruzivoflow-setup.exe'),
        )

    def test_a_section_an_editor_never_added_is_none(self):
        field = DownloadField()
        field._context = {'request': None}

        empty = StreamValue(self.page.download.stream_block, [], True)

        self.assertIsNone(field.to_representation(empty))

    def test_the_chosen_installer_drives_the_download_button(self):
        installer = self.make_installer()

        data = self.serialize({'title': 'Ruzivoflow for Windows', 'installer': installer.id})

        self.assertEqual(data['downloadUrl'], data['installer']['url'])
        self.assertEqual(data['installer']['filename'], installer.filename)
        self.assertTrue(data['installer']['sizeLabel'])

    def test_the_fallback_url_is_used_when_no_installer_is_chosen(self):
        """An editor can point at a GitHub release instead of uploading a build."""
        data = self.serialize({
            'title': 'Ruzivoflow for Windows',
            'fallbackUrl': 'https://github.com/ruzivoflow/releases/latest',
        })

        self.assertIsNone(data['installer'])
        self.assertEqual(data['downloadUrl'], 'https://github.com/ruzivoflow/releases/latest')

    def test_an_uploaded_installer_wins_over_the_fallback_url(self):
        data = self.serialize({
            'title': 'Ruzivoflow for Windows',
            'installer': self.make_installer().id,
            'fallbackUrl': 'https://github.com/ruzivoflow/releases/latest',
        })

        self.assertNotEqual(data['downloadUrl'], 'https://github.com/ruzivoflow/releases/latest')
        self.assertEqual(data['downloadUrl'], data['installer']['url'])

    def test_neither_source_leaves_the_button_with_an_empty_target(self):
        """The frontend checks for an empty string to disable the button."""
        data = self.serialize({'title': 'Ruzivoflow for Windows'})

        self.assertEqual(data['downloadUrl'], '')
        self.assertIsNone(data['installer'])

    def test_the_release_date_is_serialized_as_an_iso_string(self):
        from datetime import date

        data = self.serialize({
            'title': 'Ruzivoflow for Windows',
            'version': '0.0.1',
            'releasedOn': date(2026, 3, 9),
        })

        self.assertEqual(data['releasedOn'], '2026-03-09')
        self.assertEqual(data['version'], '0.0.1')

    def test_an_unset_release_date_is_an_empty_string_not_null(self):
        data = self.serialize({'title': 'Ruzivoflow for Windows'})

        self.assertEqual(data['releasedOn'], '')
        self.assertEqual(data['version'], '')

    def test_requirements_and_feature_items_come_through(self):
        data = self.serialize({
            'title': 'Ruzivoflow for Windows',
            'requirements': ['Windows 10 or later', '4 GB RAM'],
            'items': [
                {'icon': 'desktop_windows', 'title': 'Full canvas', 'description': 'More room.'},
            ],
        })

        self.assertEqual(data['requirements'], ['Windows 10 or later', '4 GB RAM'])
        self.assertEqual(data['items'], [
            {'icon': 'desktop_windows', 'title': 'Full canvas', 'description': 'More room.'},
        ])

    def test_the_section_carries_its_own_heading_and_artwork(self):
        data = self.serialize({
            'eyebrow': 'Desktop app',
            'title': 'Ruzivoflow for Windows',
            'subtitle': 'Native menus, full width.',
            'image': self.image.id,
        })

        self.assertEqual(data['eyebrow'], 'Desktop app')
        self.assertEqual(data['subtitle'], 'Native menus, full width.')
        self.assertTrue(data['image']['name'].startswith('download-art'))


class LegalBlockFieldTests(TestCase):
    def setUp(self):
        self.page = HomePage(title='Home', slug='home-legal')

    def serialize(self, values):
        field = LegalBlockField()
        field._context = {'request': None}
        return field.to_representation(
            StreamValue(
                self.page.legal.stream_block,
                [{'type': 'legal', 'value': value} for value in values],
                True,
            )
        )

    def test_both_documents_are_serialized_as_html_strings(self):
        data = self.serialize([{
            'privacy_policy': '<p>We keep your data private.</p>',
            'terms_of_service': '<p>Be reasonable.</p>',
        }])

        self.assertEqual(data, [{
            'privacy_policy': '<p>We keep your data private.</p>',
            'terms_of_service': '<p>Be reasonable.</p>',
        }])

    def test_an_unwritten_document_is_an_empty_string(self):
        """Both legal pages check for empty text to show their fallback notice."""
        data = self.serialize([{'privacy_policy': '<p>Policy</p>'}])

        self.assertEqual(data[0]['terms_of_service'], '')

    def test_a_page_with_no_legal_block_serializes_to_an_empty_list(self):
        self.assertEqual(self.serialize([]), [])
