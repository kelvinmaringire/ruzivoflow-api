"""drf-spectacular preprocessing hooks.

Wagtail registers its own page/documents/images API routers (under
/api/v2/, /admin/api/ and /documents/) which aren't part of this
project's REST API and can't be introspected outside of a real request
(they raise when drf-spectacular calls them during schema generation).
Excluding them keeps /api/schema/ focused on the app's actual endpoints.
"""

_EXCLUDED_PREFIXES = ("/api/v2/", "/admin/", "/documents/")


def exclude_wagtail_admin_paths(endpoints):
    return [
        endpoint for endpoint in endpoints
        if not endpoint[0].startswith(_EXCLUDED_PREFIXES)
    ]
