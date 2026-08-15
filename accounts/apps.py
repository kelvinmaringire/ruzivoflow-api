from django.apps import AppConfig


class AccountsConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'accounts'

    def ready(self):
        # Connects the auth audit receivers (see accounts/signals.py). Imported
        # for the @receiver side effects only.
        from . import signals  # noqa: F401
