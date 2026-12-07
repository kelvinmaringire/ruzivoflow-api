from django.urls import path

from . import views

app_name = "documentation"

# Included at "documentation/" in ruzivoflow/urls.py. Machine-readable routes
# come first so "llms.txt" etc. are never read as a section name.
urlpatterns = [
    path("", views.home, name="home"),
    path("llms.txt", views.llms_txt, name="llms_txt"),
    path("llms-full.txt", views.llms_full_txt, name="llms_full_txt"),
    path("index.json", views.index_json, name="index_json"),
    path("sitemap.xml", views.sitemap_xml, name="sitemap"),
    path("node-reference/", views.node_index, name="node_index"),
    path("<slug:section>/", views.section_index, name="section"),
    path("<slug:section>/<slug:slug>.md", views.page_markdown, name="page_markdown"),
    path("<slug:section>/<slug:slug>/", views.page, name="page"),
]
