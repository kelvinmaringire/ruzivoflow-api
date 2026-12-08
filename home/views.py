import os
import re

from django.conf import settings
from django.http import FileResponse, Http404, HttpResponseRedirect
from django.http.request import split_domain_port
from django.urls import reverse
from django.utils.html import strip_tags
from django.utils.safestring import mark_safe
from django.utils.text import slugify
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


HEADING_RE = re.compile(r"<h2(?P<attrs>[^>]*)>(?P<text>.*?)</h2>", re.DOTALL | re.IGNORECASE)


def heading_anchors(html):
    """Give every top-level heading an id, and return the list for the contents.

    The legal documents run to a couple of dozen sections, so they need
    linkable headings ("/terms-of-service#limitation-of-liability") and a
    contents list at the top. Editors write plain rich text in Wagtail and
    should not have to hand-write ids, so they are derived here from the
    heading text. A heading that already carries attributes is left alone -
    whatever an editor put there wins.
    """
    sections = []
    used = set()

    def replace(match):
        if match.group("attrs").strip():
            return match.group(0)

        title = strip_tags(match.group("text")).strip()
        # Legal headings are numbered ("7. Running workflows"), and the number
        # is the part most likely to move when a section is inserted, so the
        # anchor is built from the words only.
        slug = slugify(re.sub(r"^[\d.\s]+", "", title)) or "section"
        candidate, suffix = slug, 2
        while candidate in used:
            candidate, suffix = f"{slug}-{suffix}", suffix + 1
        used.add(candidate)

        sections.append({"id": candidate, "title": title})
        return f'<h2 id="{candidate}">{match.group("text")}</h2>'

    return mark_safe(HEADING_RE.sub(replace, html)), sections


class LegalPageView(TemplateView):
    """Renders one of the two legal documents from the home page's Legal panel.

    The copy is editor-owned rich text (HomePage.legal), the same source the
    API serves, so the published page and anything reading it over the API
    never drift apart. Subclasses only choose which document and how it is
    titled.
    """

    template_name = 'home/legal_page.html'
    document = ''
    heading = ''
    eyebrow = 'Legal'
    tagline = ''

    def get_context_data(self, **kwargs):
        from .models import HomePage

        context = super().get_context_data(**kwargs)
        page = HomePage.objects.live().first()

        body = ''
        if page:
            for block in page.legal:
                body = str(block.value.get(self.document) or '')
                break

        context['page'] = page
        context['heading'] = self.heading
        context['eyebrow'] = self.eyebrow
        context['tagline'] = self.tagline
        context['body'], context['sections'] = heading_anchors(body) if body else ('', [])
        return context


class PrivacyPolicyView(LegalPageView):
    document = 'privacy_policy'
    heading = 'Privacy Policy'
    tagline = 'What we collect, why we collect it, and what you can ask us to do about it.'


class TermsOfServiceView(LegalPageView):
    document = 'terms_of_service'
    heading = 'Terms of Service'
    tagline = 'The agreement covering the Ruzivoflow platform, our project work and our hosting.'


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
