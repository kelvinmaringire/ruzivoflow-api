import os

from django.conf import settings
from django.http import FileResponse, Http404, HttpResponseRedirect
from django.http.request import split_domain_port
from django.urls import reverse
from django.views.decorators.cache import never_cache

from drf_spectacular.utils import extend_schema
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import FooterSettings
from .serializers import FooterResponseSerializer, footer_payload

WWW_ROOT = os.path.join(settings.BASE_DIR, 'www')

# Hostnames that can only mean "the machine Django is running on". A real
# visitor always arrives under a domain.
LOOPBACK_HOSTS = frozenset({'localhost', '127.0.0.1', '[::1]'})


def is_local_dev(request):
    """True only for a developer hitting the backend directly on their own box.

    Both halves matter. DEBUG alone is the guarantee that production is never
    affected - it is off there (DJANGO_DEBUG=False), so nothing downstream can
    misfire no matter what Host a reverse proxy forwards. The host check then
    keeps the behaviour narrow, so running the real build locally under any
    other hostname still serves the SPA.
    """
    domain, _port = split_domain_port(request.get_host())
    return settings.DEBUG and domain in LOOPBACK_HOSTS


class FooterView(APIView):
    """GET /api/home/footer/ — site-wide footer content from Wagtail settings."""

    permission_classes = [AllowAny]

    @extend_schema(responses=FooterResponseSerializer)
    def get(self, request):
        return Response(footer_payload(FooterSettings.load(request_or_site=request), request))


@never_cache
def serve_spa(request, path=''):
    """
    Serve the Vue SPA build. Static files that were copied into www/ (e.g.
    sitemap.xml, from the frontend's public/ folder - see
    ruzivoflow-web/scripts/generate-sitemap.js) are served as-is so search
    engines get real XML instead of the SPA shell; anything else falls
    back to index.html for client-side routing.

    Nothing served here is content-hashed (index.html, sitemap.xml, robots.txt,
    ...), so it's never-cache'd - a new deploy must be visible immediately
    instead of waiting out a stale cached index.html. Contrast with /assets/,
    which is hashed and cached for a year (see ruzivoflow/urls.py).

    In local development the site root is a trap: www/ holds whatever build was
    last copied there, so it serves a stale SPA that quietly shadows the live
    one on the dev server (:9000). Nobody wants that page on :8000 - the reason
    to open the backend directly is the admin - so the root redirects there
    instead. Only the root; deep links and real files in www/ are untouched, so
    sitemap.xml and friends still answer normally.
    """
    if not path and is_local_dev(request):
        # Temporary on purpose: a 301 would be cached by the browser and would
        # follow the developer to production.
        return HttpResponseRedirect(reverse('wagtailadmin_home'))

    if path:
        candidate = os.path.realpath(os.path.join(WWW_ROOT, path))
        if candidate.startswith(os.path.realpath(WWW_ROOT) + os.sep) and os.path.isfile(candidate):
            return FileResponse(open(candidate, 'rb'))

    index_path = os.path.join(WWW_ROOT, 'index.html')
    if os.path.exists(index_path):
        return FileResponse(open(index_path, 'rb'), content_type='text/html')
    raise Http404("SPA index.html not found")
