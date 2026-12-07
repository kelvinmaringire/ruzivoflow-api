"""Server-rendered blog pages. The JSON API lives in views.py."""
import html
import random
import re

from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.html import strip_tags
from django.utils.text import Truncator

from .models import Category, Post, Tag


POSTS_PER_PAGE = 6
# Retired category: hidden from the chips, and its URL goes back to the index.
HIDDEN_CATEGORY_SLUG = "our-products"


def _excerpt(content, length):
    # Space before each tag so adjacent blocks don't run their words together.
    text = html.unescape(strip_tags(re.sub(r"<", " <", content or "")))
    return Truncator(" ".join(text.split())).chars(length)


def _published():
    return (
        Post.objects.filter(status="published")
        .select_related("author", "category", "featured_image")
        .prefetch_related("tags")
        .order_by("-created_at")
    )


def _paginate(request, queryset):
    page = Paginator(queryset, POSTS_PER_PAGE).get_page(request.GET.get("page"))
    for post in page:
        post.excerpt = _excerpt(post.content, 140)
    return {"posts": page, "page_numbers": page.paginator.get_elided_page_range(page.number, on_each_side=2, on_ends=1)}


def _categories():
    return (
        Category.objects.exclude(slug=HIDDEN_CATEGORY_SLUG)
        .annotate(posts_count=Count("posts", filter=Q(posts__status="published")))
    )


def blog_index(request):
    posts = _published()
    pool = list(posts.filter(featured_image__isnull=False)) or list(posts)
    return render(request, "blog/blog_index.html", {
        **_paginate(request, posts),
        "featured": random.choice(pool) if pool else None,
        "categories": _categories(),
    })


def category_page(request, slug):
    if slug == HIDDEN_CATEGORY_SLUG:
        return redirect("blog-index")
    category = get_object_or_404(Category, slug=slug)
    return render(request, "blog/category.html", {
        **_paginate(request, _published().filter(category=category)),
        "category": category,
        "categories": _categories(),
    })


def tag_page(request, slug):
    tag = get_object_or_404(Tag, slug=slug)
    return render(request, "blog/tag.html", {
        **_paginate(request, _published().filter(tags=tag)),
        "tag": tag,
    })


def post_detail(request, slug):
    post = get_object_or_404(_published(), slug=slug)
    post.increment_views()
    keywords = ["Ruzivoflow blog", post.category.name if post.category else ""]
    keywords += [tag.name for tag in post.tags.all()]
    return render(request, "blog/post_detail.html", {
        "post": post,
        "meta_description": post.meta_description or _excerpt(post.content, 200),
        "meta_keywords": post.meta_keywords or ", ".join(filter(None, keywords)),
    })
