from django.views.generic import TemplateView

from .models import ServicesPage


class ServicesView(TemplateView):
    template_name = "services/services_page.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["page"] = ServicesPage.objects.live().first()
        return context
