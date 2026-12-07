"""Celery beat tasks for automatic subscription renewal/expiry.

Schedule lives in ruzivoflow/settings/base.py CELERY_BEAT_SCHEDULE.
"""
from __future__ import annotations

import logging

from celery import shared_task

from . import services

logger = logging.getLogger(__name__)


@shared_task
def attempt_paystack_renewals():
    renewed = services.attempt_auto_renewals()
    logger.info("attempt_paystack_renewals: renewed %s subscription(s)", renewed)
    return renewed


@shared_task
def downgrade_expired_subscriptions():
    downgraded = services.revert_expired_subscriptions()
    logger.info("downgrade_expired_subscriptions: downgraded %s subscription(s)", downgraded)
    return downgraded
