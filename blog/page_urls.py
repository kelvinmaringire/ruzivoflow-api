"""Same paths as the Vue router, with or without a trailing slash."""
from django.urls import re_path

from . import page_views

SLUG = r"(?P<slug>[-a-zA-Z0-9_]+)"

urlpatterns = [
    re_path(r"^$|^/$", page_views.blog_index, name="blog-index"),
    re_path(rf"^/post/{SLUG}/?$", page_views.post_detail, name="blog-post"),
    re_path(rf"^/category/{SLUG}/?$", page_views.category_page, name="blog-category"),
    re_path(rf"^/tag/{SLUG}/?$", page_views.tag_page, name="blog-tag"),
]
