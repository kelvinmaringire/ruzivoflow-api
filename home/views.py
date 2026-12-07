import os

from django.conf import settings
from django.http import FileResponse, Http404, HttpResponseRedirect
from django.http.request import split_domain_port
from django.urls import reverse
from django.views.decorators.cache import never_cache
from django.views.generic import TemplateView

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


class HomeView(TemplateView):
    template_name = 'home/home_page.html'

    def get_context_data(self, **kwargs):
        from .models import HomePage

        context = super().get_context_data(**kwargs)
        context['page'] = HomePage.objects.live().first()
        return context


class FooterView(APIView):
    """GET /api/home/footer/ — site-wide footer content from Wagtail settings."""

    permission_classes = [AllowAny]

    @extend_schema(responses=FooterResponseSerializer)
    def get(self, request):
        return Response(footer_payload(FooterSettings.load(request_or_site=request), request))


@never_cache
def serve_spa(request, path=''):
    """Serve the Vue SPA build (www/index.html) under /app/."""
    return FileResponse(open(os.path.join(WWW_ROOT, 'index.html'), 'rb'), content_type='text/html')
