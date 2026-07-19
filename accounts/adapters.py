from django.conf import settings
from django.contrib.auth.models import User
from django.http import HttpResponseRedirect

from allauth.core.exceptions import ImmediateHttpResponse
from allauth.socialaccount.adapter import DefaultSocialAccountAdapter


class SocialAccountAdapter(DefaultSocialAccountAdapter):
    """
    By default allauth refuses to silently attach a Google login to an
    email that already has a password account (a sensible anti-takeover
    guard), but its fallback is its own generic "complete signup" form and
    error page - confusing for users who just registered manually and then
    tried Google. Intercept that case and send them back to our own login
    page with a message explaining what happened instead.
    """

    def pre_social_login(self, request, sociallogin):
        if sociallogin.is_existing:
            return

        email = sociallogin.user.email
        if not email or not User.objects.filter(email__iexact=email).exists():
            return

        frontend_url = settings.FRONTEND_URL.rstrip("/")
        raise ImmediateHttpResponse(
            HttpResponseRedirect(f"{frontend_url}/auth/login?error=email_registered_manually")
        )
