from django.conf import settings
from django.urls import include, path
from django.contrib import admin
from django.views.static import serve
import os  # Add this import

from wagtail.admin import urls as wagtailadmin_urls
from wagtail import urls as wagtail_urls
from wagtail.documents import urls as wagtaildocs_urls

from search import views as search_views

from rest_framework_simplejwt.views import (
    TokenObtainPairView,
    TokenRefreshView,
)

from .api import api_router
from home.views import HomeView, serve_spa  # Import the SPA view
from services.views import ServicesView
from pricing.page_views import PricingPageView
from documentation.views import home as documentation_home

urlpatterns = [
    # API routes (must come before SPA catch-all)
    path('api/v2/', api_router.urls),
    path('api/token/', TokenObtainPairView.as_view(), name='token_obtain_pair'),
    path('api/token/refresh/', TokenRefreshView.as_view(), name='token_refresh'),
    
    # Admin routes
    path("django-admin/", admin.site.urls),
    path("admin/", include(wagtailadmin_urls)),
    path("documents/", include(wagtaildocs_urls)),
    
    # Other app routes
<<<<<<< Updated upstream
    path("search/", search_views.search, name="search"),
    path('accounts/', include('accounts.urls')),
    path('content_api/', include('content_api.urls')),
    path('node_editor/', include('node_editor.urls')),
    path('thedataeditor/', include('node_editor.urls')),  # Alias for frontend compatibility
    path('blog/', include('blog.urls')),
=======
    path('api/accounts/', include('accounts.urls')),
    path('api/content_api/', include('content_api.urls')),
    path('api/node_editor/', include('node_editor.urls')),
    path('api/blog/', include('blog.urls')),
    path('api/pricing/', include('pricing.urls')),
>>>>>>> Stashed changes
    
    # Serve static assets from www/assets at /assets/
    path('assets/<path:path>', serve, {
        'document_root': os.path.join(settings.BASE_DIR, 'www', 'assets')
    }),
    path('icons/<path:path>', serve, {
        'document_root': os.path.join(settings.BASE_DIR, 'www', 'icons')
    }),
    path('favicon.ico', serve, {
        'document_root': settings.BASE_DIR,
        'path': 'www/favicon.ico'
    }),
    path('favicon.png', serve, {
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
    path('', HomeView.as_view(), name='home'),
    path('services', ServicesView.as_view(), name='services'),
    path('services/', ServicesView.as_view()),
    path('pricing', PricingPageView.as_view(), name='pricing'),
    path('pricing/', PricingPageView.as_view()),
    path('blog', include('blog.page_urls')),
    path('documentation', documentation_home, name='documentation'),
    path('documentation/', include('documentation.urls')),
    path('app/', serve_spa, name='spa'),
    path('app/<path:path>', serve_spa),  # Client-side SPA routes
]