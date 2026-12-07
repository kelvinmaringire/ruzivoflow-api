from django.test import TestCase
from django.contrib.auth.models import User
from django.utils import timezone
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file  # Wagtail helper for test images

from accounts.models import ExtendedUser
from pricing.models import Plan, Subscription


class ExtendedUserModelTest(TestCase):
    def setUp(self):
        # Create a user for testing
        self.user = User.objects.create_user(username="john", password="pass123")

    def test_profile_created_automatically(self):
        """Check that ExtendedUser profile is automatically created when a User is created."""
        profile_exists = ExtendedUser.objects.filter(user=self.user).exists()
        self.assertTrue(profile_exists)

    def test_extended_user_str(self):
        """Check that the __str__ method returns the user's full name."""
        profile = ExtendedUser.objects.get(user=self.user)
        # User has no first/last name, get_full_name() returns empty string
        self.assertEqual(profile.__str__(), self.user.get_full_name())

    def test_edit_profile_fields(self):
        """Check that you can edit basic profile fields."""
        profile = ExtendedUser.objects.get(user=self.user)
        profile.cell_no = "1234567890"
        profile.address = "123 Main St"
        profile.sex = "M"
        profile.company_name = "MyCompany"
        profile.save()

        profile.refresh_from_db()
        self.assertEqual(profile.cell_no, "1234567890")
        self.assertEqual(profile.address, "123 Main St")
        self.assertEqual(profile.sex, "M")
        self.assertEqual(profile.company_name, "MyCompany")

    def test_dob_field(self):
        """Check that the dob field can be set and retrieved correctly."""
        profile = ExtendedUser.objects.get(user=self.user)
        today = timezone.now().date()
        profile.dob = today
        profile.save()

        profile.refresh_from_db()
        self.assertEqual(profile.dob, today)

    def test_pic_field(self):
        """Check that a Wagtail image can be attached to the profile."""
        profile = ExtendedUser.objects.get(user=self.user)

        # Create a test image
        image_file = get_test_image_file(filename="test.jpg")
        image = Image.objects.create(title="Test Image", file=image_file)

        profile.pic = image
        profile.save()
        profile.refresh_from_db()

        self.assertEqual(profile.pic, image)
        self.assertEqual(profile.pic.title, "Test Image")

    def test_only_one_profile_per_user(self):
        """The signal fires on creation only - later saves must not add a second row."""
        self.user.first_name = "John"
        self.user.save()

        self.assertEqual(ExtendedUser.objects.filter(user=self.user).count(), 1)

    def test_profile_is_removed_with_the_user(self):
        self.user.delete()

        self.assertFalse(ExtendedUser.objects.filter(pk=self.user.profile.pk).exists())


class SubscriptionSyncSignalTest(TestCase):
    """sync_subscription_plan mirrors an admin's manual profile.plan edit onto
    pricing.Subscription, which is the row the rest of the app bills against."""

    def setUp(self):
        self.user = User.objects.create_user(username="jane", password="pass123")
        self.profile = self.user.profile
        self.pro = Plan.objects.get(slug="pro")

    def test_no_subscription_is_created_when_the_profile_first_appears(self):
        """Signing up is not a subscription event - only an explicit plan change is."""
        self.assertFalse(Subscription.objects.filter(user=self.user).exists())

    def test_changing_the_plan_creates_a_matching_subscription(self):
        self.profile.plan = self.pro
        self.profile.save()

        subscription = Subscription.objects.get(user=self.user)
        self.assertEqual(subscription.plan, self.pro)

    def test_changing_the_plan_again_updates_the_existing_subscription(self):
        starter = Plan.objects.get(slug="starter")
        self.profile.plan = self.pro
        self.profile.save()

        self.profile.plan = starter
        self.profile.save()

        self.assertEqual(Subscription.objects.filter(user=self.user).count(), 1)
        self.assertEqual(Subscription.objects.get(user=self.user).plan, starter)

    def test_clearing_the_plan_leaves_the_subscription_alone(self):
        self.profile.plan = self.pro
        self.profile.save()

        self.profile.plan = None
        self.profile.save()

        self.assertEqual(Subscription.objects.get(user=self.user).plan, self.pro)
