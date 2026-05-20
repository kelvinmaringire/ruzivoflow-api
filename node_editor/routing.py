from django.urls import re_path

from node_editor.consumers import ScraperSessionConsumer

websocket_urlpatterns = [
    re_path(
        r"^ws/scraper/session/(?P<session_id>[-\w]+)/$",
        ScraperSessionConsumer.as_asgi(),
    ),
    re_path(
        r"^node_editor/scraper/session/(?P<session_id>[-\w]+)/$",
        ScraperSessionConsumer.as_asgi(),
    ),
    re_path(
        r"^thedataeditor/scraper/session/(?P<session_id>[-\w]+)/$",
        ScraperSessionConsumer.as_asgi(),
    ),
]
