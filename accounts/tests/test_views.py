"""
API view tests for the accounts app.

Note the URL prefix: the DRF endpoints live under /api/accounts/ (see
ruzivoflow/urls.py). Plain /accounts/ belongs to django-allauth, and anything
it doesn't claim falls through to the SPA catch-all, which answers 200 with
index.html - so a request sent there looks like it succeeded while never
touching this app at all.
"""
from django.contrib.auth.models import User

from rest_framework import status
from rest_framework.test import APITestCase

from accounts.models import ExtendedUser
from pricing.models import Plan


class RegistrationTests(APITestCase):
    """POST /api/accounts/ - the one open endpoint in the app."""

    def setUp(self):
        self.user_data = {
            'username': 'testuser',
            'email': 'testuser@example.com',
            'password': 'testpass123',
            'first_name': 'Test',
            'last_name': 'User',
        }

    def test_create_user_success(self):
        response = self.client.post('/api/accounts/', self.user_data, format='json')

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        user = User.objects.get(username='testuser')
        self.assertEqual(user.email, 'testuser@example.com')

    def test_password_is_hashed_and_never_returned(self):
        response = self.client.post('/api/accounts/', self.user_data, format='json')

        user = User.objects.get(username='testuser')
        # create() runs set_password(), so the raw string must not survive.
        self.assertNotEqual(user.password, 'testpass123')
        self.assertTrue(user.check_password('testpass123'))
        self.assertNotIn('password', response.data)

    def test_create_user_auto_creates_extended_profile(self):
        self.client.post('/api/accounts/', self.user_data, format='json')

        user = User.objects.get(username='testuser')
        self.assertIsInstance(user.profile, ExtendedUser)
        self.assertEqual(ExtendedUser.objects.filter(user=user).count(), 1)

    def test_registration_cannot_grant_privileges(self):
        """is_staff/is_superuser are read-only, so a crafted signup body is inert."""
        response = self.client.post(
            '/api/accounts/',
            {**self.user_data, 'is_staff': True, 'is_superuser': True, 'is_active': False},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        user = User.objects.get(username='testuser')
        self.assertFalse(user.is_staff)
        self.assertFalse(user.is_superuser)
        self.assertTrue(user.is_active)

    def test_duplicate_username_is_rejected(self):
        User.objects.create_user(username='testuser', password='pass12345')

        response = self.client.post('/api/accounts/', self.user_data, format='json')

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn('username', response.data)


class UserListScopeTests(APITestCase):
    """GET /api/accounts/ is how the SPA finds its own profile - never a user directory."""

    def setUp(self):
        self.user = User.objects.create_user(
            username='owner', email='owner@example.com', password='pass12345',
        )
        self.other = User.objects.create_user(
            username='stranger', email='stranger@example.com', password='pass12345',
        )

    def test_list_requires_authentication(self):
        response = self.client.get('/api/accounts/')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_list_returns_only_the_caller(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.get('/api/accounts/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual([row['username'] for row in response.data], ['owner'])

    def test_list_does_not_leak_password_hashes(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.get('/api/accounts/')

        self.assertNotIn('password', response.data[0])


class UserUpdateTests(APITestCase):
    """GET/PATCH /api/accounts/<pk>/ - self-service profile editing."""

    def setUp(self):
        self.user = User.objects.create_user(
            username='owner',
            email='owner@example.com',
            password='pass12345',
            first_name='Original',
            last_name='Name',
        )
        self.other = User.objects.create_user(username='stranger', password='pass12345')
        self.client.force_authenticate(user=self.user)

    def test_get_user_detail(self):
        response = self.client.get(f'/api/accounts/{self.user.id}/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data['username'], 'owner')
        self.assertEqual(response.data['email'], 'owner@example.com')

    def test_update_user_patch(self):
        response = self.client.patch(
            f'/api/accounts/{self.user.id}/', {'email': 'updated@example.com'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.user.refresh_from_db()
        self.assertEqual(self.user.email, 'updated@example.com')
        self.assertEqual(self.user.first_name, 'Original')

    def test_password_change_through_patch_is_hashed(self):
        response = self.client.patch(
            f'/api/accounts/{self.user.id}/', {'password': 'brandnewpass'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password('brandnewpass'))

    def test_cannot_read_another_users_account(self):
        response = self.client.get(f'/api/accounts/{self.other.id}/')

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_cannot_edit_another_users_account(self):
        response = self.client.patch(
            f'/api/accounts/{self.other.id}/', {'email': 'hijacked@example.com'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.other.refresh_from_db()
        self.assertNotEqual(self.other.email, 'hijacked@example.com')

    def test_update_cannot_grant_privileges(self):
        response = self.client.patch(
            f'/api/accounts/{self.user.id}/', {'is_staff': True, 'is_superuser': True}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.user.refresh_from_db()
        self.assertFalse(self.user.is_staff)
        self.assertFalse(self.user.is_superuser)

    def test_update_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.patch(
            f'/api/accounts/{self.user.id}/', {'email': 'anon@example.com'}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)


class ExtendedUserViewTests(APITestCase):
    """GET/PATCH /api/accounts/extended/[<pk>/] - the ExtendedUser profile."""

    def setUp(self):
        self.user = User.objects.create_user(username='owner', password='pass12345')
        self.other = User.objects.create_user(username='stranger', password='pass12345')
        # Both profiles already exist - create_user_profile makes them.
        self.profile = self.user.profile
        self.other_profile = self.other.profile
        self.client.force_authenticate(user=self.user)

    def test_list_returns_only_the_callers_profile(self):
        response = self.client.get('/api/accounts/extended/')

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual([row['id'] for row in response.data], [self.profile.id])

    def test_list_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.get('/api/accounts/extended/')

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_update_extended_user_patch(self):
        response = self.client.patch(
            f'/api/accounts/extended/{self.profile.id}/',
            {'cell_no': '+9876543210', 'address': 'Updated Address'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.profile.refresh_from_db()
        self.assertEqual(self.profile.cell_no, '+9876543210')
        self.assertEqual(self.profile.address, 'Updated Address')

    def test_cannot_edit_another_users_profile(self):
        response = self.client.patch(
            f'/api/accounts/extended/{self.other_profile.id}/',
            {'cell_no': '+0000000000'},
            format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.other_profile.refresh_from_db()
        self.assertIsNone(self.other_profile.cell_no)

    def test_plan_is_not_client_writable(self):
        """Plans change through the payment flow only - never a profile PATCH."""
        pro = Plan.objects.get(slug='pro')
        starter_id = self.profile.plan_id
        self.assertNotEqual(starter_id, pro.id)

        response = self.client.patch(
            f'/api/accounts/extended/{self.profile.id}/', {'plan': pro.id}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.profile.refresh_from_db()
        self.assertEqual(self.profile.plan_id, starter_id)

    def test_user_is_not_client_writable(self):
        response = self.client.patch(
            f'/api/accounts/extended/{self.profile.id}/', {'user': self.other.id}, format='json',
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.profile.refresh_from_db()
        self.assertEqual(self.profile.user_id, self.user.id)

    def test_plan_detail_is_serialized_for_the_client(self):
        response = self.client.get('/api/accounts/extended/')

        plan_detail = response.data[0]['plan_detail']
        self.assertIsNotNone(plan_detail)
        self.assertEqual(plan_detail['slug'], 'starter')

    def test_plan_detail_falls_back_to_the_default_plan(self):
        """A profile with no plan row still reports the plan it is actually entitled to."""
        ExtendedUser.objects.filter(pk=self.profile.pk).update(plan=None)

        response = self.client.get('/api/accounts/extended/')

        self.assertEqual(response.data[0]['plan'], None)
        self.assertEqual(response.data[0]['plan_detail']['slug'], 'starter')

    def test_image_url_is_null_without_a_picture(self):
        response = self.client.get('/api/accounts/extended/')

        self.assertIsNone(response.data[0]['image_url'])
