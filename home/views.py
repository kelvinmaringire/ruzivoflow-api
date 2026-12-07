from django.http import FileResponse
from django.conf import settings
import os

from django.conf import settings
from django.http import FileResponse
from django.views.decorators.cache import never_cache
from django.views.generic import TemplateView

WWW_ROOT = os.path.join(settings.BASE_DIR, 'www')


class HomeView(TemplateView):
    template_name = 'home/home_page.html'

    def get_context_data(self, **kwargs):
        from .models import HomePage

        context = super().get_context_data(**kwargs)
        context['page'] = HomePage.objects.live().first()
        return context


@never_cache
def serve_spa(request, path=''):
    """Serve the Vue SPA build (www/index.html) under /app/."""
    return FileResponse(open(os.path.join(WWW_ROOT, 'index.html'), 'rb'), content_type='text/html')
