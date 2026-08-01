import os

from django.conf import settings
from django.http import FileResponse, Http404
from django.views.decorators.cache import never_cache

from drf_spectacular.utils import extend_schema
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import FooterSettings
from .serializers import FooterResponseSerializer, footer_payload

WWW_ROOT = os.path.join(settings.BASE_DIR, 'www')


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
    """
    if path:
        candidate = os.path.realpath(os.path.join(WWW_ROOT, path))
        if candidate.startswith(os.path.realpath(WWW_ROOT) + os.sep) and os.path.isfile(candidate):
            return FileResponse(open(candidate, 'rb'))

    index_path = os.path.join(WWW_ROOT, 'index.html')
    if os.path.exists(index_path):
        return FileResponse(open(index_path, 'rb'), content_type='text/html')
    raise Http404("SPA index.html not found")
