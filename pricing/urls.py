from django.urls import path

from .views import PlanListView, PricingMeView

urlpatterns = [
    path("plans/", PlanListView.as_view(), name="pricing-plans"),
    path("me/", PricingMeView.as_view(), name="pricing-me"),
]
