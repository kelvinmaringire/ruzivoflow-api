"""Server-rendered marketing page. The API endpoints live in views.py."""
from django.views.generic import TemplateView

from home.models import HomePage

from .models import PricingPage


class PricingPageView(TemplateView):
    template_name = "pricing/pricing_page.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["page"] = PricingPage.objects.live().first()
        # The desktop download section is edited on the home page.
        context["home_page"] = HomePage.objects.live().first()
        return context
