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
    """
    Serve the Vue SPA build under the prefixes it owns (/auth/, /dashboard).
    Real files in www/ are served as-is; anything else falls back to index.html
    for client-side routing. Nothing served here is content-hashed, so it is
    never cached.

    In local development www/ holds whatever build was last copied there, which
    quietly shadows the live dev server (:9000), so the SPA root (/dashboard)
    redirects to the Wagtail admin instead. Deep links and real files are
    untouched.
    """
    if not path and is_local_dev(request):
        # Temporary on purpose: a 301 would be cached by the browser.
        return HttpResponseRedirect(reverse('wagtailadmin_home'))

    if path:
        candidate = os.path.realpath(os.path.join(WWW_ROOT, path))
        if candidate.startswith(os.path.realpath(WWW_ROOT) + os.sep) and os.path.isfile(candidate):
            return FileResponse(open(candidate, 'rb'))

    index_path = os.path.join(WWW_ROOT, 'index.html')
    if os.path.exists(index_path):
        return FileResponse(open(index_path, 'rb'), content_type='text/html')
    raise Http404("SPA index.html not found")
