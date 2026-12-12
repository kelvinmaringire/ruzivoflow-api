"""
Django settings for ruzivoflow project.

Single settings module used for both local development and production
(same file, same container image - only .env differs between the two).
"""

# Build paths inside the project like this: os.path.join(BASE_DIR, ...)
import os
from datetime import timedelta

from celery.schedules import crontab
from dotenv import load_dotenv
load_dotenv()

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(PROJECT_DIR)

# SECURITY WARNING: keep the secret key used in production secret!
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY")

DEBUG = os.getenv("DJANGO_DEBUG", "True") == "True"

# SECURITY WARNING: tighten this once DJANGO_ALLOWED_HOSTS is verified to
# cover every host this is served on (see .env).
ALLOWED_HOSTS = ["*"]

# --- Python Code node sandbox ----------------------------------------------
# What one execution of user-supplied Python may consume. The memory ceiling
# is the one that protects the host: without it a single `[0] * 10**10` can
# exhaust the VPS and leave the kernel's OOM killer to pick a victim, which is
# as likely to be Postgres as the runaway itself. See
# node_editor/utils/miscellaneous/python_code/limits.py for why memory is
# capped by watching RSS rather than with RLIMIT_AS.
#
# The floor is roughly 124 MB — the measured cost of the interpreter, pandas,
# pyarrow and one parquet write — so 512 MB leaves ~380 MB for user data.
# Raise it only with the box's total RAM and the worker concurrency in mind:
# every concurrently running Python Code node can claim this much at once.
PYTHON_NODE_MEMORY_LIMIT_MB = int(os.getenv("PYTHON_NODE_MEMORY_LIMIT_MB", "512"))
PYTHON_NODE_TIMEOUT_SECONDS = int(os.getenv("PYTHON_NODE_TIMEOUT_SECONDS", "60"))
# Above the wall clock on purpose: a CPU-bound job should hit the timeout and
# its clearer message first, leaving RLIMIT_CPU as the kernel-enforced
# backstop for when the parent is too wedged to enforce anything.
PYTHON_NODE_CPU_SECONDS = int(os.getenv("PYTHON_NODE_CPU_SECONDS", "90"))


# --- Email ----------------------------------------------------------------
# One SMTP account backs both the account emails (password resets) and the
# Send Mail node. Gmail is reached over SMTP with an app password rather than
# the Gmail API: the API needs an OAuth client whose refresh token has to be
# re-minted by hand whenever it is revoked, and this app sends as one fixed
# account, so the extra moving parts bought nothing.
#
# The default backend stays the console one, so a checkout with no credentials
# in .env prints mail instead of failing — set EMAIL_BACKEND in .env to send
# for real.
def _env_flag(name: str, default: str = "False") -> bool:
    return os.getenv(name, default).strip().lower() in ("true", "1", "yes", "on")


EMAIL_BACKEND = os.getenv(
    "EMAIL_BACKEND", "django.core.mail.backends.console.EmailBackend"
)
EMAIL_HOST = os.getenv("EMAIL_HOST", "smtp.gmail.com")
EMAIL_PORT = int(os.getenv("EMAIL_PORT", "587"))
EMAIL_USE_TLS = _env_flag("EMAIL_USE_TLS", "True")
# Port 465 is implicit TLS; 587 is STARTTLS. Django rejects both flags at once.
EMAIL_USE_SSL = _env_flag("EMAIL_USE_SSL")
if EMAIL_USE_SSL:
    EMAIL_USE_TLS = False
EMAIL_HOST_USER = os.getenv("EMAIL_HOST_USER", "")
# A Google *app password* (16 characters, generated at
# myaccount.google.com/apppasswords with 2-Step Verification on). A normal
# account password is refused by smtp.gmail.com.
EMAIL_HOST_PASSWORD = os.getenv("EMAIL_HOST_PASSWORD", "")
EMAIL_TIMEOUT = int(os.getenv("EMAIL_TIMEOUT", "30"))
DEFAULT_FROM_EMAIL = os.getenv("DEFAULT_FROM_EMAIL", "") or (
    EMAIL_HOST_USER or "no-reply@ruzivoflow.com"
)

# What recipients see on Send Mail node messages. Gmail rewrites From to the
# authenticated account unless this address is a verified "Send mail as" alias
# on it, so it defaults to the account itself rather than to an address that
# would silently not be used — see node_editor/utils/mail/gmail.py.
MAIL_FROM_ADDRESS = os.getenv("MAIL_FROM_ADDRESS", "") or DEFAULT_FROM_EMAIL
MAIL_FROM_NAME = os.getenv("MAIL_FROM_NAME", "") or "Ruzivoflow"


# Application definition

INSTALLED_APPS = [
    "daphne",
    "channels",
    "home",
    "accounts",
    "node_editor",
    "blog",
    "pricing",
    "services",
    "documentation",
    "discovery",

    "wagtail.contrib.forms",
    "wagtail.contrib.redirects",
    "wagtail.contrib.settings",
    "wagtail.embeds",
    "wagtail.sites",
    "wagtail.users",
    "wagtail.snippets",
    "wagtail.documents",
    "wagtail.images",
    "wagtail.search",
    "wagtail.admin",
    "wagtail",
    'wagtail.api.v2',

    "modelcluster",
    "taggit",
    "django_filters",
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.sites",

    "wagtail_modeladmin",
    "rest_framework",
    "rest_framework_simplejwt",
    "drf_spectacular",
    "corsheaders",

    "allauth",
    "allauth.account",
    "allauth.socialaccount",
    "allauth.socialaccount.providers.google",
]

############### New Settings ################

SITE_ID = 1

CORS_ALLOW_ALL_ORIGINS = True

CSRF_TRUSTED_ORIGINS = [
    "http://localhost:9000",
    "http://127.0.0.1:9000",
    "http://0.0.0.0:8000",
    "https://ruzivoflow.com",
    "https://www.ruzivoflow.com",
]

# In production, Traefik terminates TLS and forwards plain HTTP to this
# container, so Django only sees "http" unless it's told to trust the
# proxy's X-Forwarded-Proto header. Without this, request.build_absolute_uri()
# (used by allauth to build the Google OAuth redirect_uri) comes out as
# "http://ruzivoflow.com/..." instead of "https://...", which Google
# rejects as a redirect_uri_mismatch since only the https:// one is
# registered in the Cloud Console. Harmless in local dev: nothing sends an
# X-Forwarded-Proto header there, so this setting has no effect.
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")



REST_FRAMEWORK = {

    'DEFAULT_AUTHENTICATION_CLASSES': (
        'rest_framework_simplejwt.authentication.JWTAuthentication',
    ),
    'DEFAULT_SCHEMA_CLASS': 'drf_spectacular.openapi.AutoSchema',
}

SPECTACULAR_SETTINGS = {
    'TITLE': 'Ruzivoflow API',
    'DESCRIPTION': 'Node-editor workflow engine, accounts, billing and content API.',
    'VERSION': '1.0.0',
    'SERVE_INCLUDE_SCHEMA': False,
    'SCHEMA_PATH_PREFIX': '/api/',
    'PREPROCESSING_HOOKS': ['ruzivoflow.schema_hooks.exclude_wagtail_admin_paths'],
}

SIMPLE_JWT = {
    "ACCESS_TOKEN_LIFETIME": timedelta(days=1),
    "REFRESH_TOKEN_LIFETIME": timedelta(days=7),
    "SIGNING_KEY": os.getenv("DJANGO_SECRET_KEY"),
}


############### Google social login (django-allauth) ################

AUTHENTICATION_BACKENDS = [
    # Usernames first, so an identifier that is one account's username and
    # another's email address still logs in the owner of the username
    # (accounts/backends.py explains the rest).
    "django.contrib.auth.backends.ModelBackend",
    "accounts.backends.EmailBackend",
    "allauth.account.auth_backends.AuthenticationBackend",
]

# The SPA (Quasar) lives on a different origin in dev than the API. After
# allauth finishes the Google OAuth dance server-side, the bridge view in
# accounts/views.py redirects back here with a JWT pair so the SPA can log
# itself in exactly like it does for username/password (see auth-store.js).
#
# No silent fallback on purpose: a missing FRONTEND_URL in production used
# to quietly default to "http://localhost:9000", so Google logins on real
# devices ended in an ERR_CONNECTION_REFUSED redirect to someone's laptop
# dev server. Fail loudly at startup instead.
FRONTEND_URL = os.getenv("FRONTEND_URL")
if not FRONTEND_URL:
    from django.core.exceptions import ImproperlyConfigured
    raise ImproperlyConfigured(
        "FRONTEND_URL is not set. Add it to .env - e.g. FRONTEND_URL=https://ruzivoflow.com "
        "in production, FRONTEND_URL=http://localhost:9000 for local dev."
    )

# Discovery files (discovery/: robots.txt, sitemaps, llms.txt, security.txt).
# PUBLIC_SITE_URL pins the absolute URLs they print. ALLOWED_HOSTS is "*", so
# without it the URLs come from the request's Host header, which anyone can
# forge, and the responses are publicly cacheable. Set it in production, e.g.
# PUBLIC_SITE_URL=https://ruzivoflow.com; leave it empty for local dev.
PUBLIC_SITE_URL = os.getenv("PUBLIC_SITE_URL", "").rstrip("/")
# RFC 9116 security.txt. Contact must be a monitored mailto: or https: URI.
# Expires is deliberately a fixed date (RFC 9116 §2.5.5, under a year out):
# discovery's tests fail once it is within 30 days, as a reminder to renew it.
SECURITY_TXT_CONTACT = os.getenv("SECURITY_TXT_CONTACT", "mailto:security@ruzivoflow.com")
SECURITY_TXT_EXPIRES = os.getenv("SECURITY_TXT_EXPIRES", "2027-12-01T00:00:00Z")

# Fallback safety net: if allauth ever redirects here through some path
# other than our own explicit `next=` (e.g. a stray retry while a partial
# Django session already exists), send it to our JWT bridge instead of
# Django's default /accounts/profile/ or one of allauth's own account
# management pages ("Account Connections" etc.) - the SPA user should
# never see allauth's own templates.
LOGIN_REDIRECT_URL = "/api/accounts/social/jwt-redirect/"

# Redirects Google sign-ins that collide with an existing password account
# back to the frontend with a clear message instead of allauth's own
# generic "complete signup" form (see accounts/adapters.py).
SOCIALACCOUNT_ADAPTER = "accounts.adapters.SocialAccountAdapter"

# Provider app config lives in settings (not the DB "Social Application"
# admin screen), so a fresh docker deploy works without a manual admin step.
SOCIALACCOUNT_PROVIDERS = {
    "google": {
        "APPS": [
            {
                "client_id": os.getenv("Client_ID"),
                "secret": os.getenv("Client_secret"),
                "key": "",
            },
        ],
        "SCOPE": ["profile", "email"],
        "AUTH_PARAMS": {"access_type": "online"},
        "OAUTH_PKCE_ENABLED": True,
    }
}

# Skip allauth's intermediate "continue?" confirmation page so clicking
# "Continue with Google" goes straight to Google's consent screen.
SOCIALACCOUNT_LOGIN_ON_GET = True
SOCIALACCOUNT_AUTO_SIGNUP = True
# Google already verifies the email address; don't make allauth re-verify it.
ACCOUNT_EMAIL_VERIFICATION = "none"

############### End Google social login ################


############### End New Settings ################


MIDDLEWARE = [
    "ruzivoflow.middleware.request_log.RequestLogMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "corsheaders.middleware.CorsMiddleware", # New MIDDLEWARE
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "allauth.account.middleware.AccountMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "wagtail.contrib.redirects.middleware.RedirectMiddleware",
]

# Everything logs to stdout through the root handler; the container runtime
# collects it. Human-readable format locally, one JSON object per line in
# production (DJANGO_DEBUG=False).
LOG_LEVEL = os.getenv("DJANGO_LOG_LEVEL", "INFO").upper()

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "dev": {
            "format": "[{levelname}] {name}: {message}",
            "style": "{",
        },
        "json": {
            "()": "ruzivoflow.log_formatters.JsonFormatter",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            # stdout, not the StreamHandler default of stderr: log collectors
            # tend to tag anything on stderr as an error regardless of the
            # record's own level.
            "stream": "ext://sys.stdout",
            "formatter": "dev" if DEBUG else "json",
        },
    },
    # The root handler is what makes logging.getLogger(__name__) work in
    # node_editor.*, pricing.*, accounts.* etc. Without it those loggers have
    # no handler anywhere on their chain and fall through to logging's
    # lastResort handler (stderr, WARNING+, no timestamp/logger/level).
    "root": {
        "handlers": ["console"],
        "level": LOG_LEVEL,
    },
    "loggers": {
        # Explicit level so raising DJANGO_LOG_LEVEL for noise control doesn't
        # silently drop the request access log.
        "ruzivoflow.request": {
            "level": "INFO",
        },
        # Same reasoning for the auth audit trail (accounts/auth_log.py): it is
        # what the "Accounts / Auth" Grafana dashboard reads, so raising
        # DJANGO_LOG_LEVEL to quieten the app must not blind the dashboard.
        "accounts.auth": {
            "level": "INFO",
        },
        # Same again for the node editor's execution and audit trails
        # (node_editor\run_log.py), behind the "Node Editor / Workflow Runs"
        # dashboard. node_editor.runs is written from the Celery worker, where
        # `celery -l warning` sets Celery's own loggers but leaves these alone
        # (CELERY_WORKER_HIJACK_ROOT_LOGGER is off, see below).
        "node_editor.runs": {
            "level": "INFO",
        },
        "node_editor.activity": {
            "level": "INFO",
        },
        # Django's own DEFAULT_LOGGING attaches a console handler to "django"
        # that is filtered to DEBUG-only. Take it over so django.request 5xx
        # logs reach the root handler in production, without double-printing
        # locally.
        "django": {
            "handlers": ["console"],
            "level": "INFO",
            "propagate": False,
        },
        "celery": {
            "level": "WARNING",
        },
        "celery.worker": {
            "level": "WARNING",
        },
        "celery.beat": {
            "level": "WARNING",
        },
        # Chatty at INFO on every management command now that root has a
        # handler ("NumExpr defaulting to N threads.").
        "numexpr": {
            "level": "WARNING",
        },
    },
}

ROOT_URLCONF = "ruzivoflow.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [
            os.path.join(PROJECT_DIR, "templates"),
        ],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "ruzivoflow.wsgi.application"
ASGI_APPLICATION = "ruzivoflow.asgi.application"

CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels_redis.core.RedisChannelLayer",
        "CONFIG": {
            "hosts": [os.getenv("REDIS_URL", "redis://redis:6379/0")],
        },
    },
}

# Merge / join node resource limits (override via environment)
MERGE_MAX_INPUT_ROWS = int(os.getenv("MERGE_MAX_INPUT_ROWS", "2000000"))
MERGE_MAX_RESULT_ROWS = int(os.getenv("MERGE_MAX_RESULT_ROWS", "5000000"))
MERGE_MAX_MEMORY_MB = int(os.getenv("MERGE_MAX_MEMORY_MB", "1024"))
MERGE_TIMEOUT_SECONDS = int(os.getenv("MERGE_TIMEOUT_SECONDS", "300"))


# Internationalization
# https://docs.djangoproject.com/en/5.2/topics/i18n/

LANGUAGE_CODE = "en-us"

TIME_ZONE = "UTC"

USE_I18N = True

USE_TZ = True

# Celery (broker/result backend: Redis container in docker-compose)
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", CELERY_BROKER_URL)
CELERY_ACCEPT_CONTENT = ["json"]
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_TIMEZONE = TIME_ZONE
# Celery replaces the root logger's handlers with its own on worker startup
# unless this is off - which would undo the LOGGING config above inside the
# worker, exactly where pricing/tasks.py and the node_editor tasks log.
CELERY_WORKER_HIJACK_ROOT_LOGGER = False
CELERY_BEAT_SCHEDULE = {
    "dispatch-due-workflow-schedules": {
        "task": "node_editor.scheduler.tasks.dispatch_due_schedules",
        "schedule": 60.0,
    },
    "pricing-attempt-paystack-renewals": {
        "task": "pricing.tasks.attempt_paystack_renewals",
        "schedule": crontab(minute=0),
    },
    "pricing-downgrade-expired-subscriptions": {
        "task": "pricing.tasks.downgrade_expired_subscriptions",
        "schedule": crontab(minute=30),
    },
}

# Paystack (see pricing/gateways/paystack.py). Keys are stored lowercase in .env
# alongside this project's other mixed-case env vars (Client_ID, Client_secret) —
# kept as-is rather than renamed to avoid churn against a working .env.
PAYSTACK_SECRET_KEY = os.getenv("paystack_secret_key")
PAYSTACK_PUBLIC_KEY = os.getenv("paystack_public_key")
# https://docs.djangoproject.com/en/5.2/ref/settings/#databases

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("POSTGRES_DB"),
        "USER": os.getenv("POSTGRES_USER"),
        "PASSWORD": os.getenv("POSTGRES_PASSWORD"),
        "HOST": os.getenv("POSTGRES_HOST", "db"),  # 👈 use POSTGRES_HOST
        "PORT": os.getenv("POSTGRES_PORT", 5432),  # 👈 use POSTGRES_PORT
    }
}



# Password validation
# https://docs.djangoproject.com/en/5.2/ref/settings/#auth-password-validators

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]


# Static files (CSS, JavaScript, Images)
# https://docs.djangoproject.com/en/5.2/howto/static-files/

STATICFILES_FINDERS = [
    "django.contrib.staticfiles.finders.FileSystemFinder",
    "django.contrib.staticfiles.finders.AppDirectoriesFinder",
]

STATICFILES_DIRS = [
    os.path.join(PROJECT_DIR, "static"),
    os.path.join(BASE_DIR, "www")
]

STATIC_ROOT = os.path.join(BASE_DIR, "static")
STATIC_URL = "/static/"

MEDIA_ROOT = os.path.join(BASE_DIR, "media")
MEDIA_URL = "/media/"

# Default storage settings
# See https://docs.djangoproject.com/en/5.2/ref/settings/#std-setting-STORAGES
STORAGES = {
    "default": {
        "BACKEND": "django.core.files.storage.FileSystemStorage",
    },
    "staticfiles": {
        "BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage",
    },
}

# Django sets a maximum of 1000 fields per form by default, but particularly complex page models
# can exceed this limit within Wagtail's page editor.
DATA_UPLOAD_MAX_NUMBER_FIELDS = 10_000


# Wagtail settings

WAGTAIL_SITE_NAME = "ruzivoflow"

# Search
# https://docs.wagtail.org/en/stable/topics/search/backends.html
WAGTAILSEARCH_BACKENDS = {
    "default": {
        "BACKEND": "wagtail.search.backends.database",
    }
}

# Base URL to use when referring to full URLs within the Wagtail admin backend -
# e.g. in notification emails. Don't include '/admin' or a trailing slash
WAGTAILADMIN_BASE_URL = "http://example.com"

# Allowed file extensions for documents in the document library.
# This can be omitted to allow all files, but note that this may present a security risk
# if untrusted users are allowed to upload files -
# see https://docs.wagtail.org/en/stable/advanced_topics/deploying.html#user-uploaded-files
WAGTAILDOCS_EXTENSIONS = [
    'csv', 'docx', 'key', 'odt', 'pdf', 'pptx', 'rtf', 'txt', 'xlsx', 'zip', 'apk', 'exe',
    # ML / pipeline artifacts (parquet data, joblib preprocessors & bundles, LightGBM .txt models)
    'parquet', 'joblib',
]

WAGTAILIMAGES_EXTENSIONS = ["gif", "jpg", "jpeg", "png", "webp", "svg"]

try:
    from .local import *
except ImportError:
    pass
