"""Resolve Wagtail Node templates from dispatcher handler ids."""
from __future__ import annotations

from typing import Optional

from node_editor.models import Node


def resolve_node_template(node_type: str) -> Optional[Node]:
    from node_editor.dispatcher import READER_FUNCTIONS

    node_type = str(node_type)
    candidates = [node_type]
    handler = READER_FUNCTIONS.get(node_type)
    if handler is not None:
        for key, fn in READER_FUNCTIONS.items():
            if fn is handler and key not in candidates:
                candidates.append(key)

    for candidate in candidates:
        node = Node.objects.filter(html_id=candidate).first()
        if node is not None:
            return node
        node = Node.objects.filter(type=candidate).first()
        if node is not None:
            return node
    return None
