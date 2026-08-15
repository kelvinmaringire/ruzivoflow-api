"""
Tests for the auth audit trail (accounts/auth_log.py + accounts/signals.py).

These assert on the *structured* fields rather than the message text, because
the fields are the contract: the "Accounts / Auth" dashboard in the
ruzivoflow-monitoring repo matches on `event` values literally, so renaming
one silently empties a panel. They also pin down the two things that must
never end up in a log line - the submitted password, and a duplicate event
for a single login.
"""
import json
import logging

from django.contrib.auth.models import User
from django.test import RequestFactory, TestCase

from rest_framework import status
from rest_framework.test import APITestCase

from accounts.adapters import SocialAccountAdapter
from accounts.auth_log import client_ip
from ruzivoflow.log_formatters import JsonFormatter

from allauth.core.exceptions import ImmediateHttpResponse


TOKEN_URL = '/api/token/'
REFRESH_URL = '/api/token/refresh/'
REGISTER_URL = '/api/accounts/'
CHANGE_URL = '/api/accounts/change_password/'
RESET_URL = '/api/accounts/password_reset/'
CONFIRM_URL = '/api/accounts/password_reset_confirm/'


class AuthLogCaptureMixin:
    """Captures accounts.auth records and exposes them as field dicts."""

    def auth_events(self, records):
        return [
            {key: getattr(record, key, None) for key in (
                'event', 'outcome', 'auth_method', 'username', 'user_id',
                'ip', 'reason', 'path',
            )}
            for record in records
            if record.name == 'accounts.auth'
        ]

    def assertEventNames(self, records, expected):
        self.assertEqual([e['event'] for e in self.auth_events(records)], expected)


class LoginLoggingTests(AuthLogCaptureMixin, APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='pilot', password='goodpass123')

    def test_successful_jwt_login_is_logged_once(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            response = self.client.post(
                TOKEN_URL, {'username': 'pilot', 'password': 'goodpass123'}, format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        events = self.auth_events(captured.records)
        self.assertEqual(len(events), 1, 'a single login must not log twice')
        self.assertEqual(events[0]['event'], 'login_success')
        self.assertEqual(events[0]['outcome'], 'success')
        self.assertEqual(events[0]['auth_method'], 'password')
        self.assertEqual(events[0]['username'], 'pilot')

    def test_wrong_password_logs_a_failure_at_warning(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            response = self.client.post(
                TOKEN_URL, {'username': 'pilot', 'password': 'nope'}, format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        events = self.auth_events(captured.records)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['event'], 'login_failed')
        self.assertEqual(events[0]['outcome'], 'failure')
        self.assertEqual(events[0]['username'], 'pilot')
        self.assertEqual(events[0]['reason'], 'invalid_credentials')
        self.assertEqual(captured.records[0].levelno, logging.WARNING)

    def test_unknown_username_is_recorded_so_stuffing_is_visible(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(
                TOKEN_URL, {'username': 'admin', 'password': 'hunter2'}, format='json',
            )

        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'login_failed')
        self.assertEqual(events[0]['username'], 'admin')

    def test_malformed_login_request_is_logged_too(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            response = self.client.post(TOKEN_URL, {'username': 'pilot'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'login_failed')
        self.assertEqual(events[0]['reason'], 'invalid_request')

    def test_the_password_never_reaches_the_log(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(
                TOKEN_URL, {'username': 'pilot', 'password': 'goodpass123'}, format='json',
            )
            self.client.post(
                TOKEN_URL, {'username': 'pilot', 'password': 'S3cretGuess!'}, format='json',
            )

        formatter = JsonFormatter()
        rendered = ' '.join(formatter.format(r) for r in captured.records)
        self.assertNotIn('goodpass123', rendered)
        self.assertNotIn('S3cretGuess!', rendered)

    def test_session_login_is_logged_as_a_session_login(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.force_login(self.user)

        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'login_success')
        self.assertEqual(events[0]['auth_method'], 'session')
        self.assertEqual(events[0]['user_id'], self.user.pk)

    def test_logout_is_logged(self):
        self.client.force_login(self.user)

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.logout()

        self.assertEventNames(captured.records, ['logout'])

    def test_rejected_refresh_token_is_logged(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            response = self.client.post(
                REFRESH_URL, {'refresh': 'not-a-real-token'}, format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'token_refresh_failed')
        self.assertEqual(events[0]['outcome'], 'failure')


class RegistrationLoggingTests(AuthLogCaptureMixin, APITestCase):
    def test_signup_success_is_logged_with_the_new_user_id(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            response = self.client.post(
                REGISTER_URL,
                {'username': 'newbie', 'password': 'freshpass123', 'email': 'n@example.com'},
                format='json',
            )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'signup_success')
        self.assertEqual(events[0]['auth_method'], 'password')
        self.assertEqual(events[0]['user_id'], User.objects.get(username='newbie').pk)

    def test_rejected_signup_logs_field_names_not_values(self):
        User.objects.create_user(username='taken', password='pass12345')

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(
                REGISTER_URL,
                {'username': 'taken', 'password': 'SomeSecret123'},
                format='json',
            )

        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'signup_failed')
        self.assertEqual(events[0]['outcome'], 'failure')
        self.assertIn('username', captured.records[0].invalid_fields)
        self.assertNotIn('SomeSecret123', JsonFormatter().format(captured.records[0]))


class PasswordLoggingTests(AuthLogCaptureMixin, APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='owner', password='oldpass123')

    def test_password_change_logs_success(self):
        self.client.force_authenticate(user=self.user)

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(
                CHANGE_URL,
                {'old_password': 'oldpass123', 'new_password': 'newpass456'},
                format='json',
            )

        self.assertEventNames(captured.records, ['password_change_success'])

    def test_password_change_with_wrong_old_password_logs_a_failure(self):
        self.client.force_authenticate(user=self.user)

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(
                CHANGE_URL,
                {'old_password': 'wrong', 'new_password': 'newpass456'},
                format='json',
            )

        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'password_change_failed')
        self.assertEqual(events[0]['reason'], 'wrong_old_password')

    def test_reset_request_records_whether_the_account_existed(self):
        """The HTTP response is identical either way (anti-enumeration); the
        log is where the difference has to show up."""
        self.user.email = 'owner@example.com'
        self.user.save(update_fields=['email'])

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(RESET_URL, {'email': 'owner@example.com'}, format='json')
            self.client.post(RESET_URL, {'email': 'nobody@example.com'}, format='json')

        self.assertTrue(captured.records[0].account_exists)
        self.assertFalse(captured.records[1].account_exists)

    def test_invalid_reset_token_is_logged(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(
                CONFIRM_URL,
                {'uid': 'bogus', 'token': 'bogus', 'new_password': 'newpass456'},
                format='json',
            )

        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'password_reset_failed')
        self.assertEqual(events[0]['reason'], 'unknown_uid')


class SocialLoginLoggingTests(AuthLogCaptureMixin, TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username='googler', email='googler@example.com', password='pass12345',
        )

    def test_bridge_logs_a_completed_google_login(self):
        self.client.force_login(self.user)

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.get('/api/accounts/social/jwt-redirect/')

        self.assertEventNames(captured.records, ['social_login_completed'])
        self.assertEqual(self.auth_events(captured.records)[0]['auth_method'], 'google')

    def test_bridge_logs_a_failed_google_login(self):
        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.get('/api/accounts/social/jwt-redirect/')

        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'social_login_failed')
        self.assertEqual(events[0]['outcome'], 'failure')
        self.assertEqual(events[0]['reason'], 'no_session_at_bridge')

    def test_blocked_google_login_is_logged_by_the_adapter(self):
        """The adapter raises before allauth sends pre_social_login, so this
        event has to come from the adapter itself or it is lost."""
        sociallogin = _fake_sociallogin(email='googler@example.com')
        request = RequestFactory().get('/accounts/google/login/callback/')

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            with self.assertRaises(ImmediateHttpResponse):
                SocialAccountAdapter().pre_social_login(request, sociallogin)

        events = self.auth_events(captured.records)
        self.assertEqual(events[0]['event'], 'social_login_blocked')
        self.assertEqual(events[0]['reason'], 'email_registered_manually')
        self.assertEqual(events[0]['auth_method'], 'google')


class ClientIpTests(TestCase):
    """Traefik sits in front in production, so REMOTE_ADDR alone is useless."""

    def test_forwarded_for_wins_and_only_the_first_hop_is_kept(self):
        request = RequestFactory().get(
            '/', HTTP_X_FORWARDED_FOR='203.0.113.4, 10.0.0.1', REMOTE_ADDR='10.0.0.1',
        )

        self.assertEqual(client_ip(request), '203.0.113.4')

    def test_falls_back_to_remote_addr(self):
        request = RequestFactory().get('/', REMOTE_ADDR='198.51.100.7')

        self.assertEqual(client_ip(request), '198.51.100.7')

    def test_no_request_is_not_an_error(self):
        self.assertIsNone(client_ip(None))


class JsonShapeTests(APITestCase):
    """Production emits one JSON object per line and Grafana parses it with
    LogQL's `| json`; if a field stops being a top-level key the dashboard
    panel filtering on it goes blank."""

    def test_event_fields_are_top_level_json_keys(self):
        User.objects.create_user(username='pilot', password='goodpass123')

        with self.assertLogs('accounts.auth', level='INFO') as captured:
            self.client.post(
                TOKEN_URL, {'username': 'pilot', 'password': 'goodpass123'}, format='json',
            )

        payload = json.loads(JsonFormatter().format(captured.records[0]))
        self.assertEqual(payload['logger'], 'accounts.auth')
        self.assertEqual(payload['event'], 'login_success')
        self.assertEqual(payload['outcome'], 'success')
        self.assertEqual(payload['auth_method'], 'password')
        self.assertEqual(payload['username'], 'pilot')


def _fake_sociallogin(email):
    """Minimal stand-in for allauth's SocialLogin - the adapter only reads
    is_existing, user.email, user.get_username() and account.provider."""
    from types import SimpleNamespace

    return SimpleNamespace(
        is_existing=False,
        user=User(username='', email=email),
        account=SimpleNamespace(provider='google'),
    )
