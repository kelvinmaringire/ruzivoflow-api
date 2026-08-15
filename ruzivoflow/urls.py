from django.conf import settings
from django.urls import include, path
from django.contrib import admin
from django.views.decorators.cache import cache_control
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
from home.views import serve_spa  # Import the SPA view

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
    path('', serve_spa, name='spa'),
    path('<path:path>', serve_spa),  # Catch-all for SPA routes
]