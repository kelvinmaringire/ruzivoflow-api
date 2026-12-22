"""Thumbs up / down on an assistant answer -> the local row and LangSmith.

    record_feedback(run_id, user, score=1, comment="Spot on")

Only the user who made the request can rate it. A second rating replaces the
first, here and in LangSmith (the feedback id is derived from the run id).
"""
from __future__ import annotations

import logging
import uuid

from .models import AssistantRun
from .tracing import get_client, tracing_enabled

logger = logging.getLogger(__name__)

FEEDBACK_KEY = "user_score"
_NAMESPACE = uuid.UUID("2f0c5f1e-8a35-4b55-9a57-2b8c3c0e7a11")  # fixed: ids must stay stable


class FeedbackNotFound(Exception):
    """No run with that id belongs to the user."""


def feedback_id_for(run_id) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, str(run_id))


def record_feedback(run_id, user, *, score: int, comment: str = "") -> AssistantRun:
    """``score`` is 1 (thumbs up) or 0 (thumbs down)."""
    if score not in (0, 1):
        raise ValueError("score must be 0 or 1")
    run = AssistantRun.objects.filter(pk=run_id, user=user).first()
    if run is None:
        raise FeedbackNotFound(run_id)

    first_rating = run.feedback_score is None
    run.feedback_score, run.feedback_comment = score, comment
    run.save(update_fields=["feedback_score", "feedback_comment"])

    if tracing_enabled():
        _send(run, first_rating)
    return run


def _send(run: AssistantRun, first_rating: bool) -> None:
    client = get_client()
    feedback_id = feedback_id_for(run.pk)
    try:
        if first_rating:
            client.create_feedback(
                run.pk, FEEDBACK_KEY, score=run.feedback_score, comment=run.feedback_comment or None,
                feedback_id=feedback_id,
                source_info={"user_id": run.user_id},
            )
        else:
            client.update_feedback(feedback_id, score=run.feedback_score, comment=run.feedback_comment or None)
    except Exception:
        # The rating is saved locally either way.
        logger.warning("Could not send feedback for run %s to LangSmith", run.pk, exc_info=True)
