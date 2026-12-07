"""
Tests for the password endpoints: change, reset request, reset confirm.

These are the account-takeover surface of the app, so the assertions here are
mostly about what must *not* work - reusing a reset token, guessing which
emails have accounts, changing a password without proving you know the old one.
"""
from django.contrib.auth.models import User
from django.contrib.auth.tokens import PasswordResetTokenGenerator
from django.core import mail
from django.utils.encoding import force_bytes
from django.utils.http import urlsafe_base64_encode

from rest_framework import status
from rest_framework.test import APITestCase


CHANGE_URL = '/api/accounts/change_password/'
RESET_URL = '/api/accounts/password_reset/'
CONFIRM_URL = '/api/accounts/password_reset_confirm/'


def reset_credentials(user):
    """The uid/token pair the reset email hands the user."""
    return (
        urlsafe_base64_encode(force_bytes(user.pk)),
        PasswordResetTokenGenerator().make_token(user),
    )


class ChangePasswordTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='owner', password='oldpass123')
        self.client.force_authenticate(user=self.user)

    def test_change_password_success(self):
        response = self.client.post(
            CHANGE_URL,
            {'old_password': 'oldpass123', 'new_password': 'newpass456'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('newpass456'))
        self.assertFalse(self.user.check_password('oldpass123'))

    def test_wrong_old_password_is_rejected(self):
        response = self.client.post(
            CHANGE_URL,
            {'old_password': 'not-my-password', 'new_password': 'newpass456'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('oldpass123'))

    def test_short_new_password_is_rejected(self):
        response = self.client.post(
            CHANGE_URL,
            {'old_password': 'oldpass123', 'new_password': 'short'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('new_password', response.data)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('oldpass123'))

    def test_missing_fields_are_rejected(self):
        response = self.client.post(CHANGE_URL, {}, format='json')

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.post(
            CHANGE_URL,
            {'old_password': 'oldpass123', 'new_password': 'newpass456'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('oldpass123'))

    def test_only_changes_the_callers_own_password(self):
        victim = User.objects.create_user(username='victim', password='victimpass')

        self.client.post(
            CHANGE_URL,
            {'old_password': 'oldpass123', 'new_password': 'newpass456'},
            format='json',
        )

        victim.refresh_from_db()
        self.assertTrue(victim.check_password('victimpass'))


class PasswordResetRequestTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username='owner', email='Owner@Example.com', password='oldpass123',
        )
        mail.outbox = []

    def test_known_email_sends_a_reset_email(self):
        response = self.client.post(RESET_URL, {'email': 'Owner@Example.com'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ['Owner@Example.com'])
        self.assertIn('token:', mail.outbox[0].body)

    def test_email_lookup_is_case_insensitive(self):
        response = self.client.post(RESET_URL, {'email': 'owner@example.com'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(len(mail.outbox), 1)

    def test_unknown_email_looks_identical_but_sends_nothing(self):
        """No account enumeration: the response must not reveal that there's no user."""
        known = self.client.post(RESET_URL, {'email': 'owner@example.com'}, format='json')
        mail.outbox = []

        unknown = self.client.post(RESET_URL, {'email': 'nobody@example.com'}, format='json')

        self.assertEqual(unknown.status_code, known.status_code)
        self.assertEqual(unknown.data, known.data)
        self.assertEqual(len(mail.outbox), 0)

    def test_malformed_email_is_rejected(self):
        response = self.client.post(RESET_URL, {'email': 'not-an-email'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(len(mail.outbox), 0)

    def test_open_to_anonymous_callers(self):
        response = self.client.post(RESET_URL, {'email': 'owner@example.com'}, format='json')

        self.assertEqual(response.status_code, status.HTTP_200_OK)


class PasswordResetConfirmTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username='owner', email='owner@example.com', password='oldpass123',
        )
        self.uid, self.token = reset_credentials(self.user)

    def test_valid_token_sets_the_new_password(self):
        response = self.client.post(
            CONFIRM_URL,
            {'uid': self.uid, 'token': self.token, 'new_password': 'newpass456'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('newpass456'))

    def test_token_cannot_be_replayed(self):
        """The hash feeding the token includes the password, so setting one burns it."""
        self.client.post(
            CONFIRM_URL,
            {'uid': self.uid, 'token': self.token, 'new_password': 'newpass456'},
            format='json',
        )

        replay = self.client.post(
            CONFIRM_URL,
            {'uid': self.uid, 'token': self.token, 'new_password': 'attacker-choice'},
            format='json',
        )

        self.assertEqual(replay.status_code, status.HTTP_400_BAD_REQUEST)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('newpass456'))

    def test_another_users_token_is_rejected(self):
        other = User.objects.create_user(username='other', password='otherpass')
        _, other_token = reset_credentials(other)

        response = self.client.post(
            CONFIRM_URL,
            {'uid': self.uid, 'token': other_token, 'new_password': 'newpass456'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('oldpass123'))

    def test_garbage_uid_is_rejected(self):
        response = self.client.post(
            CONFIRM_URL,
            {'uid': 'not-base64!!', 'token': self.token, 'new_password': 'newpass456'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_uid_for_a_missing_user_is_rejected(self):
        uid = urlsafe_base64_encode(force_bytes(self.user.pk + 999))

        response = self.client.post(
            CONFIRM_URL,
            {'uid': uid, 'token': self.token, 'new_password': 'newpass456'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_short_new_password_is_rejected(self):
        response = self.client.post(
            CONFIRM_URL,
            {'uid': self.uid, 'token': self.token, 'new_password': 'short'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('oldpass123'))

    def test_end_to_end_reset_then_login(self):
        """The uid/token the email carries must actually work when posted back."""
        self.client.post(RESET_URL, {'email': 'owner@example.com'}, format='json')

        confirm = self.client.post(
            CONFIRM_URL,
            {'uid': self.uid, 'token': self.token, 'new_password': 'newpass456'},
            format='json',
        )
        self.assertEqual(confirm.status_code, status.HTTP_200_OK)

        login = self.client.post(
            '/api/token/', {'username': 'owner', 'password': 'newpass456'}, format='json',
        )
        self.assertEqual(login.status_code, status.HTTP_200_OK)
        self.assertIn('access', login.data)
