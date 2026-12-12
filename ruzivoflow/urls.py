from django.conf import settings
from django.urls import include, path
from django.contrib import admin
from django.views.decorators.cache import cache_control
from django.views.generic import RedirectView
from django.views.static import serve
import os  # Add this import

from wagtail.admin import urls as wagtailadmin_urls
from wagtail.documents import urls as wagtaildocs_urls

from accounts.views import (
    LoggingTokenObtainPairView,
    LoggingTokenRefreshView,
)
from drf_spectacular.views import (
    SpectacularAPIView,
    SpectacularSwaggerView,
)

from .api import api_router
from home.views import (
    HomeView,
    PrivacyPolicyView,
    TermsOfServiceView,
    serve_spa,  # Import the SPA view
)
from services.views import ServicesView
from pricing.page_views import PricingPageView
from documentation.views import home as documentation_home

urlpatterns = [
    # API routes (must come before SPA catch-all)
    path('api/v2/', api_router.urls),
    # SimpleJWT's stock views, subclassed only to write the auth audit log
    # (accounts/auth_log.py) - the token behaviour itself is unchanged.
    path('api/token/', LoggingTokenObtainPairView.as_view(), name='token_obtain_pair'),
    path('api/token/refresh/', LoggingTokenRefreshView.as_view(), name='token_refresh'),

    # OpenAPI schema + Swagger UI
    path('api/schema/', SpectacularAPIView.as_view(), name='schema'),
    path('api/docs/', SpectacularSwaggerView.as_view(url_name='schema'), name='swagger-ui'),

    # django-allauth: provides /accounts/google/login/ and
    # /accounts/google/login/callback/ (Google OAuth redirect URIs).
    path("accounts/", include("allauth.urls")),

    # Admin routes
    path("django-admin/", admin.site.urls),
    path("admin/", include(wagtailadmin_urls)),
    path("documents/", include(wagtaildocs_urls)),
    
    # Other app routes
    path('api/accounts/', include('accounts.urls')),
    path('api/home/', include('home.urls')),
    path('api/content_api/', include('content_api.urls')),
    path('api/node_editor/', include('node_editor.urls')),
    path('api/blog/', include('blog.urls')),
    path('api/pricing/', include('pricing.urls')),
    
    # Serve static assets from www/assets at /assets/.
    # These filenames are content-hashed by the Vite build (e.g. index.1bca839a.js),
    # so a new deploy always gets a new URL - safe to cache for a year as immutable.
    path('assets/<path:path>', cache_control(max_age=31536000, public=True, immutable=True)(serve), {
        'document_root': os.path.join(settings.BASE_DIR, 'www', 'assets')
    }),
    # icons/ and the favicons are copied from public/ as-is (stable filenames, not
    # content-hashed), so they get a short cache instead of the assets/ immutable one -
    # an updated icon should show up within a day rather than being stuck for a year.
    path('icons/<path:path>', cache_control(max_age=86400, public=True)(serve), {
        'document_root': os.path.join(settings.BASE_DIR, 'www', 'icons')
    }),
    path('favicon.ico', cache_control(max_age=86400, public=True)(serve), {
        'document_root': settings.BASE_DIR,
        'path': 'www/favicon.ico'
    }),
    path('favicon.png', cache_control(max_age=86400, public=True)(serve), {
        'document_root': settings.BASE_DIR,
        'path': 'www/favicon.png'
    }),
]

if settings.DEBUG:
    from django.conf.urls.static import static
    from django.contrib.staticfiles.urls import staticfiles_urlpatterns

    # Serve static and media files from development server
    urlpatterns += staticfiles_urlpatterns()
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

# SPA catch-all: serve index.html for all other routes
# This must be last to catch all non-API routes
# Replace Wagtail's catch-all with SPA serving
urlpatterns += [
    # robots.txt, sitemap.xml, llms.txt, security.txt... (discovery/urls.py)
    path('', include('discovery.urls')),
    path('', HomeView.as_view(), name='home'),
    path('services', ServicesView.as_view(), name='services'),
    path('services/', ServicesView.as_view()),
    path('pricing', PricingPageView.as_view(), name='pricing'),
    path('pricing/', PricingPageView.as_view()),
    path('blog', include('blog.page_urls')),
    path('documentation', documentation_home, name='documentation'),
    path('documentation/', include('documentation.urls')),
    # Legal documents. The footer and the signup pages link to these exact
    # paths, and the copy is the Legal panel of the Wagtail home page.
    path('terms-of-service', TermsOfServiceView.as_view(), name='terms-of-service'),
    path('terms-of-service/', TermsOfServiceView.as_view()),
    path('privacy-policy', PrivacyPolicyView.as_view(), name='privacy-policy'),
    path('privacy-policy/', PrivacyPolicyView.as_view()),
    # Vue SPA. These prefixes mirror the SPA's own routes
    # (ruzivoflow-web/src/router/routes.js), so the dev server on :9000 and this
    # app serve the application at identical URLs. The marketing nav already
    # links to /auth/login and /dashboard, and allauth redirects to
    # {FRONTEND_URL}/auth/social/callback.
    path('auth/', RedirectView.as_view(url='/auth/login', permanent=False)),
    path('auth/<path:path>', serve_spa, name='spa-auth'),
    path('dashboard', serve_spa, name='spa'),
    path('dashboard/', serve_spa),
    path('dashboard/<path:path>', serve_spa),

    # The SPA used to be mounted at /app/, which never matched a client-side
    # route and so always rendered the SPA's own 404. Keep old links working.
    path('app/', RedirectView.as_view(url='/dashboard', permanent=False)),
    path('app/<path:path>', RedirectView.as_view(url='/dashboard', permanent=False)),
]