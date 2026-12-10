"""
Tests for logging in with an email address (accounts/backends.py).

The login form has one identifier field, so these pin down both halves of
that: an email address works, and the username path it shares the field with
is untouched - including the collision case where one account's username is
another account's email, which must not hand out the wrong session.

They go through /api/token/ rather than calling the backend directly, because
the SPA's login is the reason the backend exists and the view is what the
backend ordering in AUTHENTICATION_BACKENDS actually affects.
"""
from django.contrib.auth import authenticate
from django.contrib.auth.models import User
from django.test import TestCase

from rest_framework import status
from rest_framework.test import APITestCase


TOKEN_URL = '/api/token/'

PASSWORD = 'correct-horse-7'


class EmailLoginAPITests(APITestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username='jane',
            email='Jane.Doe@example.com',
            password=PASSWORD,
        )

    def post_login(self, identifier, password=PASSWORD):
        return self.client.post(
            TOKEN_URL, {'username': identifier, 'password': password}, format='json',
        )

    def test_username_still_logs_in(self):
        response = self.post_login('jane')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn('access', response.data)

    def test_email_logs_in(self):
        response = self.post_login('jane.doe@example.com')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn('access', response.data)

    def test_email_is_case_insensitive(self):
        # The form lowercases what was typed before sending it, and the stored
        # address keeps whatever case the user signed up with - so the two
        # only ever meet case-insensitively.
        response = self.post_login('JANE.DOE@EXAMPLE.COM')

        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_wrong_password_with_a_real_email_is_rejected(self):
        response = self.post_login('jane.doe@example.com', password='not-the-password')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_unknown_email_is_rejected(self):
        response = self.post_login('nobody@example.com')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_inactive_account_is_rejected_by_email(self):
        self.user.is_active = False
        self.user.save(update_fields=['is_active'])

        response = self.post_login('jane.doe@example.com')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_empty_email_field_is_not_an_identifier(self):
        # Accounts created without an address (admin-made, or imported) all
        # share email='', which must never be a way in.
        User.objects.create_user(username='noaddress', password=PASSWORD)

        response = self.post_login('')

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)


class EmailBackendTests(TestCase):
    def test_username_wins_over_someone_elses_email(self):
        # ModelBackend is listed first precisely for this: 'shared@example.com'
        # is owner's username and other's email address.
        owner = User.objects.create_user(
            username='shared@example.com', password=PASSWORD,
        )
        User.objects.create_user(
            username='other', email='shared@example.com', password='a-different-pw',
        )

        self.assertEqual(
            authenticate(username='shared@example.com', password=PASSWORD), owner,
        )

    def test_the_account_whose_password_matches_is_the_one_returned(self):
        # User.email carries no unique constraint, so duplicates are possible.
        User.objects.create_user(
            username='first', email='dupe@example.com', password=PASSWORD,
        )
        second = User.objects.create_user(
            username='second', email='dupe@example.com', password='second-pw-9',
        )

        self.assertEqual(
            authenticate(username='dupe@example.com', password='second-pw-9'), second,
        )
