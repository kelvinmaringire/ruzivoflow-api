from django.urls import path

from .views import FooterView

urlpatterns = [
    path("footer/", FooterView.as_view(), name="home-footer"),
]
