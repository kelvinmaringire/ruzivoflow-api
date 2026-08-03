"""
Tests for the Google sign-in bridge.

Two pieces cooperate: SocialAccountAdapter decides whether allauth is allowed
to attach a Google identity to an email, and social_jwt_redirect turns the
resulting Django session into the JWT pair the SPA actually understands.
"""
from types import SimpleNamespace
from urllib.parse import urlparse, parse_qs

from django.conf import settings
from django.contrib.auth.models import User
from django.test import RequestFactory, TestCase

from allauth.core.exceptions import ImmediateHttpResponse
from rest_framework_simplejwt.tokens import AccessToken, RefreshToken

from accounts.adapters import SocialAccountAdapter


REDIRECT_URL = '/api/accounts/social/jwt-redirect/'


class SocialJWTRedirectTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='googler', password='pass12345')
        self.frontend = settings.FRONTEND_URL.rstrip('/')

    def test_anonymous_visitor_is_sent_back_to_login_with_an_error(self):
        response = self.client.get(REDIRECT_URL)

        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            response['Location'], f'{self.frontend}/auth/login?error=google_auth_failed',
        )

    def test_authenticated_user_gets_tokens_in_the_url_fragment(self):
        self.client.force_login(self.user)

        response = self.client.get(REDIRECT_URL)

        self.assertEqual(response.status_code, 302)
        url, separator, fragment = response['Location'].partition('#')
        self.assertEqual(url, f'{self.frontend}/auth/social/callback')
        self.assertEqual(separator, '#')

        params = parse_qs(fragment)
        self.assertIn('access', params)
        self.assertIn('refresh', params)

    def test_tokens_are_never_placed_in_the_query_string(self):
        """A query string is sent to the server (and logged); a fragment is not."""
        self.client.force_login(self.user)

        response = self.client.get(REDIRECT_URL)

        self.assertEqual(urlparse(response['Location']).query, '')

    def test_the_issued_tokens_belong_to_the_signed_in_user(self):
        self.client.force_login(self.user)

        response = self.client.get(REDIRECT_URL)
        params = parse_qs(response['Location'].partition('#')[2])

        access = AccessToken(params['access'][0])
        refresh = RefreshToken(params['refresh'][0])
        # SimpleJWT 5.5 serializes the user_id claim as a string; the SPA reads
        # this claim, so the type is part of the contract, not an accident.
        self.assertEqual(access['user_id'], str(self.user.id))
        self.assertEqual(refresh['user_id'], str(self.user.id))


class SocialAccountAdapterTests(TestCase):
    """pre_social_login guards against a Google login silently taking over an
    existing password account."""

    def setUp(self):
        self.adapter = SocialAccountAdapter()
        self.request = RequestFactory().get('/accounts/google/login/callback/')
        self.frontend = settings.FRONTEND_URL.rstrip('/')

    @staticmethod
    def sociallogin(email, is_existing=False):
        return SimpleNamespace(is_existing=is_existing, user=SimpleNamespace(email=email))

    def test_blocks_a_google_login_for_an_email_that_already_has_an_account(self):
        User.objects.create_user(username='owner', email='owner@example.com', password='pass12345')

        with self.assertRaises(ImmediateHttpResponse) as caught:
            self.adapter.pre_social_login(self.request, self.sociallogin('owner@example.com'))

        response = caught.exception.response
        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            response['Location'], f'{self.frontend}/auth/login?error=email_registered_manually',
        )

    def test_the_email_match_is_case_insensitive(self):
        User.objects.create_user(username='owner', email='Owner@Example.com', password='pass12345')

        with self.assertRaises(ImmediateHttpResponse):
            self.adapter.pre_social_login(self.request, self.sociallogin('owner@example.com'))

    def test_allows_a_brand_new_email_through(self):
        self.adapter.pre_social_login(self.request, self.sociallogin('newcomer@example.com'))

    def test_allows_an_already_connected_google_account_through(self):
        """Returning Google users match on the social account, so the email
        collision check must not fire for them."""
        User.objects.create_user(username='owner', email='owner@example.com', password='pass12345')

        self.adapter.pre_social_login(
            self.request, self.sociallogin('owner@example.com', is_existing=True),
        )

    def test_allows_a_login_with_no_email_through(self):
        self.adapter.pre_social_login(self.request, self.sociallogin(''))
