"""
Mint the long-lived Gmail refresh token the Send Mail node sends with.

Run once per deployment (and again only if the token is revoked). The account
that signs in is the one Gmail sends from — ringazm@gmail.com — while
recipients see MAIL_FROM_ADDRESS; see node_editor/utils/mail/gmail.py for the
send-as alias that makes that masking real.

    python manage.py gmail_authorize --redirect-uri https://ruzivoflow.com/oauth2/callback

The redirect URI must be one already listed under "Authorized redirect URIs"
on the OAuth client, or Google rejects the consent request with
redirect_uri_mismatch. Nothing has to be listening on it: the command prints a
URL, you approve in a browser, Google redirects to that URI with ``?code=...``
in the query string, and you paste that code back here. A one-time admin task
does not justify a permanently exposed callback view in the app.

Two things about the consent screen are worth getting right before running
this, because both produce a token that works today and fails later:

- Publish the app. While the consent screen is in "Testing", Google expires
  refresh tokens after 7 days.
- Approve the ``gmail.send`` scope. The command also requests
  ``gmail.settings.basic``, read-only, used solely so the node can check the
  send-as alias and warn when recipients would see the wrong From address.
"""
from __future__ import annotations

import os

import requests
from django.core.management.base import BaseCommand, CommandError

from node_editor.utils.mail.gmail import (
    GMAIL_SEND_SCOPE,
    GMAIL_SETTINGS_SCOPE,
    TOKEN_URL,
    sender_account,
)

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"


class Command(BaseCommand):
    help = "Obtain a Gmail API refresh token for the Send Mail node."

    def add_arguments(self, parser):
        parser.add_argument(
            "--redirect-uri",
            required=True,
            help="A redirect URI already registered on the OAuth client.",
        )
        parser.add_argument(
            "--client-id",
            default=os.getenv("GMAIL_CLIENT_ID", ""),
            help="Defaults to GMAIL_CLIENT_ID from the environment.",
        )
        parser.add_argument(
            "--client-secret",
            default=os.getenv("GMAIL_CLIENT_SECRET", ""),
            help="Defaults to GMAIL_CLIENT_SECRET from the environment.",
        )

    def handle(self, *args, **options):
        client_id = (options["client_id"] or "").strip()
        client_secret = (options["client_secret"] or "").strip()
        redirect_uri = options["redirect_uri"].strip()

        if not client_id or not client_secret:
            raise CommandError(
                "Set GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET (or pass --client-id "
                "/ --client-secret). Both come from the OAuth 2.0 Client ID in "
                "Google Cloud Console → APIs & Services → Credentials."
            )

        scope = f"{GMAIL_SEND_SCOPE} {GMAIL_SETTINGS_SCOPE}"
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": scope,
            # offline + consent together are what actually returns a refresh
            # token. Without prompt=consent Google reuses a prior grant and
            # returns only an access token, which is the usual reason this
            # comes back with refresh_token missing.
            "access_type": "offline",
            "prompt": "consent",
            "include_granted_scopes": "true",
        }
        url = f"{AUTH_URL}?{requests.compat.urlencode(params)}"

        self.stdout.write("")
        self.stdout.write(self.style.MIGRATE_HEADING("1. Open this URL and approve access"))
        self.stdout.write(f"   Sign in as {sender_account()}.")
        self.stdout.write("")
        self.stdout.write(url)
        self.stdout.write("")
        self.stdout.write(self.style.MIGRATE_HEADING("2. Paste the code from the redirect"))
        self.stdout.write(
            f"   The browser lands on {redirect_uri}?code=... (the page itself may\n"
            "   fail to load — that is fine). Copy the value of the code parameter."
        )
        self.stdout.write("")

        code = input("   code= ").strip()
        if not code:
            raise CommandError("No code entered.")

        response = requests.post(
            TOKEN_URL,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": redirect_uri,
            },
            timeout=30,
        )
        if response.status_code >= 400:
            raise CommandError(f"Token exchange failed ({response.status_code}): {response.text}")

        payload = response.json()
        refresh_token = payload.get("refresh_token")
        if not refresh_token:
            raise CommandError(
                "Google returned no refresh_token. This happens when the account "
                "has already granted this client: revoke it at "
                "https://myaccount.google.com/permissions and run this again."
            )

        self.stdout.write("")
        self.stdout.write(self.style.SUCCESS("Add this to the server environment (.env):"))
        self.stdout.write("")
        self.stdout.write(f"GMAIL_REFRESH_TOKEN={refresh_token}")
        self.stdout.write("")
        self.stdout.write(
            self.style.WARNING(
                "Treat it like a password — it sends mail as this account until revoked."
            )
        )
