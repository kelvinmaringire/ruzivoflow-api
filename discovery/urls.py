"""Root-level discovery files: /robots.txt, /sitemap.xml, /llms.txt and friends.

Included at "" in ruzivoflow/urls.py, before the page routes, so none of these
paths can ever fall through to an HTML view or the SPA shell.
"""
from django.urls import path
from django.views.generic import RedirectView

from . import views

app_name = "discovery"

urlpatterns = [
    path("robots.txt", views.robots_txt, name="robots"),
    path("sitemap.xml", views.sitemap_index, name="sitemap"),
    path("sitemap-pages.xml", views.sitemap_pages, name="sitemap_pages"),
    path("sitemap-blog.xml", views.sitemap_blog, name="sitemap_blog"),
    path("llms.txt", views.llms_txt, name="llms"),
    path("llms-full.txt", views.llms_full_txt, name="llms_full"),
    path("humans.txt", views.humans_txt, name="humans"),
    path(".well-known/security.txt", views.security_txt, name="security"),
    # RFC 9116 §3: the root location is a legacy fallback; point it at the canonical file.
    path("security.txt", RedirectView.as_view(url="/.well-known/security.txt", permanent=True)),
]
