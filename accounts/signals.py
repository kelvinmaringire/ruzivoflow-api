"""Auth audit receivers, connected from AccountsConfig.ready().

These cover the login paths that don't run through one of our own views:
Django's session logins (wagtail/django admin), every failed credential check
(including the JWT one - SimpleJWT calls django.contrib.auth.authenticate(),
which fires user_login_failed for us), and allauth's Google flow.

The successful *JWT* login is the one case a signal can't see: SimpleJWT mints
tokens without ever calling django.contrib.auth.login(), so no user_logged_in
is sent. That one is logged by LoggingTokenObtainPairView in views.py.
"""
from django.contrib.auth.signals import (
    user_logged_in,
    user_logged_out,
    user_login_failed,
)
from django.dispatch import receiver

from allauth.account.signals import user_signed_up
from allauth.socialaccount.signals import (
    pre_social_login,
    social_account_added,
    social_account_removed,
)

from .auth_log import FAILURE, log_auth_event

# Where the provider stashed by pre_social_login lives until user_logged_in
# runs. Django's user_logged_in fires from inside login(), before allauth
# sends its own (sociallogin-carrying) signal, so the marker has to be set on
# the request on the way in rather than read from the later signal.
_SOCIAL_MARKER = "_ruzivoflow_social_login"


@receiver(pre_social_login)
def mark_social_login(request, sociallogin, **kwargs):
    """Remember which provider this request is authenticating against.

    Fires after the adapter's pre_social_login hook (so a login our adapter
    blocks never gets here - accounts/adapters.py logs that case itself) and
    after sociallogin.lookup(), so is_existing is already resolved.
    """
    try:
        setattr(
            request,
            _SOCIAL_MARKER,
            {
                "provider": sociallogin.account.provider,
                "is_existing": bool(sociallogin.is_existing),
            },
        )
    except AttributeError:
        # Never let audit bookkeeping break a real login.
        pass


@receiver(user_logged_in)
def log_login_success(sender, request, user, **kwargs):
    social = getattr(request, _SOCIAL_MARKER, None) if request is not None else None
    if social:
        log_auth_event(
            "login_success",
            request=request,
            user=user,
            auth_method=social["provider"],
            returning_identity=social["is_existing"],
        )
        return

    # A session login that isn't the Google flow: the Django/Wagtail admin.
    log_auth_event("login_success", request=request, user=user, auth_method="session")


@receiver(user_login_failed)
def log_login_failed(sender, credentials, request=None, **kwargs):
    """Django scrubs password-like values out of `credentials` before sending
    this, so what's left is the identifier that was tried - exactly what a
    credential-stuffing dashboard needs."""
    credentials = credentials or {}
    attempted = credentials.get("username") or credentials.get("email")
    log_auth_event(
        "login_failed",
        request=request,
        username=attempted,
        outcome=FAILURE,
        auth_method="password",
        reason="invalid_credentials",
    )


@receiver(user_logged_out)
def log_logout(sender, request, user, **kwargs):
    # user is None when an already-anonymous session calls logout().
    if user is None:
        return
    log_auth_event("logout", request=request, user=user)


@receiver(user_signed_up)
def log_social_signup(request, user, **kwargs):
    """allauth's signup signal - i.e. a first-time Google user. Password
    registrations go through UserListCreate, which logs its own signup event."""
    sociallogin = kwargs.get("sociallogin")
    provider = sociallogin.account.provider if sociallogin is not None else "session"
    log_auth_event("signup_success", request=request, user=user, auth_method=provider)


@receiver(social_account_added)
def log_social_account_linked(request, sociallogin, **kwargs):
    log_auth_event(
        "social_account_linked",
        request=request,
        user=sociallogin.user,
        auth_method=sociallogin.account.provider,
    )


@receiver(social_account_removed)
def log_social_account_unlinked(request, socialaccount, **kwargs):
    log_auth_event(
        "social_account_unlinked",
        request=request,
        user=socialaccount.user,
        auth_method=socialaccount.provider,
    )
