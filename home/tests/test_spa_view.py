"""
Tests for serve_spa, the catch-all that serves the Vue build.

It is the last URL pattern in the project (see ruzivoflow/urls.py), so it
answers every request the API did not claim. Two things make it worth testing
carefully: it reads files straight off disk from a user-supplied path, and it
decides whether a request gets real content or the SPA shell - getting that
wrong serves index.html to search engines asking for sitemap.xml.

WWW_ROOT is patched onto a temp directory so the assertions do not depend on
whichever build happens to be checked out.
"""
import os
import shutil
import tempfile
from unittest import mock

from django.http import Http404
from django.test import RequestFactory, TestCase

from home.views import serve_spa


INDEX_HTML = b'<!doctype html><title>Ruzivoflow</title>'
SITEMAP_XML = b'<?xml version="1.0"?><urlset></urlset>'


class ServeSpaTestCase(TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.addCleanup(shutil.rmtree, self.outside, True)

        self.write(self.root, 'index.html', INDEX_HTML)
        self.write(self.root, 'sitemap.xml', SITEMAP_XML)
        self.write(self.root, 'robots.txt', b'User-agent: *\n')
        os.makedirs(os.path.join(self.root, 'assets'), exist_ok=True)
        self.write(os.path.join(self.root, 'assets'), 'index.abc123.js', b'console.log(1)')

        # A file the web root must never be able to reach.
        self.write(self.outside, 'secret.env', b'DJANGO_SECRET_KEY=hunter2')

        patcher = mock.patch('home.views.WWW_ROOT', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.factory = RequestFactory()

    @staticmethod
    def write(directory, name, content):
        with open(os.path.join(directory, name), 'wb') as handle:
            handle.write(content)

    def get(self, path=''):
        """Call the view directly - a traversal path would be normalised away
        by the test client before the view ever saw it."""
        return serve_spa(self.factory.get(f'/{path}'), path)

    @staticmethod
    def body(response):
        return b''.join(response.streaming_content)


class SpaShellTests(ServeSpaTestCase):
    def test_the_site_root_serves_the_shell(self):
        response = self.get('')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.body(response), INDEX_HTML)

    def test_an_spa_route_falls_back_to_the_shell_for_client_side_routing(self):
        response = self.get('dashboard/editor')

        self.assertEqual(self.body(response), INDEX_HTML)

    def test_a_deep_unknown_path_still_gets_the_shell(self):
        response = self.get('blog/post/some-article')

        self.assertEqual(self.body(response), INDEX_HTML)

    def test_the_shell_is_served_as_html(self):
        response = self.get('')

        self.assertEqual(response['Content-Type'], 'text/html')

    def test_a_missing_build_is_a_404_rather_than_a_500(self):
        os.remove(os.path.join(self.root, 'index.html'))

        with self.assertRaises(Http404):
            self.get('dashboard/editor')


class StaticFileTests(ServeSpaTestCase):
    def test_sitemap_is_served_as_itself_not_the_shell(self):
        """Search engines must get real XML back, not the SPA."""
        response = self.get('sitemap.xml')

        self.assertEqual(self.body(response), SITEMAP_XML)

    def test_robots_is_served_as_itself(self):
        response = self.get('robots.txt')

        self.assertEqual(self.body(response), b'User-agent: *\n')

    def test_a_nested_real_file_is_served(self):
        response = self.get('assets/index.abc123.js')

        self.assertEqual(self.body(response), b'console.log(1)')

    def test_a_directory_is_not_mistaken_for_a_file(self):
        response = self.get('assets')

        self.assertEqual(self.body(response), INDEX_HTML)


class PathTraversalTests(ServeSpaTestCase):
    """The requested path is user input, so it must not be able to leave the
    web root. Each of these should quietly fall back to the shell."""

    def assertServesShell(self, path):
        self.assertEqual(self.body(self.get(path)), INDEX_HTML)

    def test_a_relative_escape_cannot_read_a_neighbouring_file(self):
        escape = os.path.relpath(
            os.path.join(self.outside, 'secret.env'), self.root,
        ).replace(os.sep, '/')

        # FileResponse streams, so read the body once.
        body = self.body(self.get(escape))

        self.assertNotIn(b'hunter2', body)
        self.assertEqual(body, INDEX_HTML)

    def test_a_plain_parent_traversal_is_refused(self):
        self.assertServesShell('../secret.env')

    def test_a_repeated_parent_traversal_is_refused(self):
        self.assertServesShell('../../../../etc/passwd')

    def test_a_traversal_hidden_mid_path_is_refused(self):
        self.assertServesShell('assets/../../secret.env')

    def test_an_absolute_path_is_refused(self):
        self.assertServesShell(os.path.join(self.outside, 'secret.env'))

    def test_a_path_that_only_shares_a_prefix_with_the_root_is_refused(self):
        """`startswith` on the directory name alone would let /www-backup
        through; the check appends a separator to stop exactly that."""
        sibling = f'{self.root}-backup'
        os.makedirs(sibling, exist_ok=True)
        self.addCleanup(shutil.rmtree, sibling, True)
        self.write(sibling, 'secret.env', b'DJANGO_SECRET_KEY=hunter2')

        response = self.get(os.path.join(sibling, 'secret.env'))

        self.assertEqual(self.body(response), INDEX_HTML)


class PrefixRootTests(ServeSpaTestCase):
    """An empty path is the prefix root - /dashboard - which the signed-in
    navbar links to. It used to redirect to the Wagtail admin on a developer's
    own machine, which sent anyone clicking Dashboard into the CMS; it now
    serves the app, the same as the deep links under it and the same as
    production."""

    def get(self, path='', host='localhost:8000'):
        request = self.factory.get(f'/{path}', HTTP_HOST=host)
        return serve_spa(request, path)

    def test_the_prefix_root_serves_the_app_in_local_dev(self):
        with self.settings(DEBUG=True):
            response = self.get('')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.body(response), INDEX_HTML)

    def test_no_loopback_host_is_diverted(self):
        for host in ('127.0.0.1:8000', 'LOCALHOST:8000', '[::1]:8000'):
            with self.subTest(host=host), self.settings(DEBUG=True):
                response = self.get('', host=host)

                self.assertEqual(response.status_code, 200)
                self.assertEqual(self.body(response), INDEX_HTML)

    def test_production_serves_the_app_at_the_prefix_root(self):
        with self.settings(DEBUG=False):
            response = self.get('', host='ruzivoflow.com')

        self.assertEqual(self.body(response), INDEX_HTML)

    def test_spa_deep_links_are_unchanged(self):
        with self.settings(DEBUG=True):
            response = self.get('blog/post/some-article')

        self.assertEqual(self.body(response), INDEX_HTML)

    def test_real_files_in_www_are_still_served(self):
        with self.settings(DEBUG=True):
            response = self.get('sitemap.xml')

        self.assertEqual(self.body(response), SITEMAP_XML)


class CachingTests(ServeSpaTestCase):
    """Nothing served here is content-hashed, so a deploy has to be visible at
    once rather than waiting out a cached index.html."""

    def test_the_shell_is_never_cached(self):
        response = self.get('')

        self.assertIn('no-cache', response['Cache-Control'])
        self.assertIn('max-age=0', response['Cache-Control'])

    def test_static_files_served_here_are_never_cached_either(self):
        response = self.get('sitemap.xml')

        self.assertIn('no-cache', response['Cache-Control'])
