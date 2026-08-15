from django.conf import settings
from django.contrib.auth.models import User
from django.http import HttpResponseRedirect

from allauth.core.exceptions import ImmediateHttpResponse
from allauth.socialaccount.adapter import DefaultSocialAccountAdapter

from .auth_log import FAILURE, log_auth_event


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

        # Raising here means allauth's pre_social_login *signal* never fires,
        # so accounts/signals.py can't see this one - log it on the spot.
        #
        # Read nothing off `sociallogin` beyond what the guard above already
        # needs: at this point its `user` is allauth's unsaved draft built from
        # Google's payload (username may be blank or absent), and an audit line
        # is never a good reason for the adapter to start depending on more of
        # allauth's internal shape than the decision itself does.
        log_auth_event(
            "social_login_blocked",
            request=request,
            username=getattr(sociallogin.user, "username", None) or None,
            outcome=FAILURE,
            auth_method=getattr(
                getattr(sociallogin, "account", None), "provider", "google"
            ),
            reason="email_registered_manually",
            email=email,
        )

        frontend_url = settings.FRONTEND_URL.rstrip("/")
        raise ImmediateHttpResponse(
            HttpResponseRedirect(f"{frontend_url}/auth/login?error=email_registered_manually")
        )
