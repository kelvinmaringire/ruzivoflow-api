from django.urls import re_path

from node_editor.consumers import WorkflowLiveConsumer, WorkflowRunConsumer

websocket_urlpatterns = [
    re_path(
        r"^ws/workflow/run/(?P<run_id>\d+)/$",
        WorkflowRunConsumer.as_asgi(),
    ),
    re_path(
        r"^node_editor/workflow/run/(?P<run_id>\d+)/$",
        WorkflowRunConsumer.as_asgi(),
    ),
    re_path(
        r"^ws/workflow/(?P<workflow_id>\d+)/live/$",
        WorkflowLiveConsumer.as_asgi(),
    ),
    re_path(
        r"^node_editor/workflow/(?P<workflow_id>\d+)/live/$",
        WorkflowLiveConsumer.as_asgi(),
    ),
]
