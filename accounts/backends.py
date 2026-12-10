"""Authentication backends layered on top of Django's own.

The SPA's login form takes one identifier field, and users consistently type
the address they signed up with rather than the username they were given, so
`EmailBackend` lets either one through. It only resolves *emails*: plain
usernames are left to `django.contrib.auth.backends.ModelBackend`, which is
listed ahead of it in `AUTHENTICATION_BACKENDS` and therefore still wins when
an identifier happens to be both somebody's username and somebody else's
email address.

This sits at the `authenticate()` level on purpose, so every password login
path gets it at once - the SPA's /api/token/ (SimpleJWT calls
django.contrib.auth.authenticate()), allauth's own forms, and the Django and
Wagtail admins - and the audit log in accounts/signals.py keeps working
unchanged, because a rejection here still ends in the single
`user_login_failed` signal Django sends after every backend has had a turn.
"""
from django.contrib.auth import get_user_model
from django.contrib.auth.backends import ModelBackend


class EmailBackend(ModelBackend):
    """Authenticate with an email address in place of a username."""

    def authenticate(self, request, username=None, password=None, **kwargs):
        UserModel = get_user_model()
        # SimpleJWT and allauth both send the typed identifier as `username`;
        # allauth's email flows send `email`. Accept whichever arrived.
        identifier = username or kwargs.get(UserModel.USERNAME_FIELD) or kwargs.get("email")
        if not identifier or not password:
            return None

        # Django's User.email is not unique, so an address can legitimately
        # belong to more than one account; the one whose password matches is
        # the one that was meant. Ordered by pk so the outcome doesn't depend
        # on the database's row order.
        users = UserModel._default_manager.filter(email__iexact=identifier).order_by("pk")

        matched = None
        for user in users:
            if user.check_password(password):
                matched = user
                break

        if matched is None:
            # Same timing-attack mitigation ModelBackend applies to an unknown
            # username: hash once so "no such email" costs what a wrong
            # password costs.
            UserModel().set_password(password)
            return None

        # Deliberately after the password check, and mirroring ModelBackend:
        # an inactive account is a silent failure, not a different one.
        return matched if self.user_can_authenticate(matched) else None
