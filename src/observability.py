"""Structured, async-friendly logging for metrics and alerts.

Emits single-line JSON to stdout (which CloudWatch ingests verbatim from an ECS
Fargate task). When ``cloudwatch_log_group`` is configured this is where a
``boto3`` ``put_log_events`` / EMF sink would be attached; the call sites all go
through :func:`emit_metrics` and :func:`emit_alert` so that swap is local.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from src.config import settings

logger = logging.getLogger("sentinel")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(settings.log_level.upper())
    logger.propagate = False


def _emit(kind: str, payload: dict[str, Any]) -> None:
    record = {"kind": kind, "service": settings.app_name, **payload}
    logger.info(json.dumps(record, default=str))


async def emit_metrics(metrics: dict[str, Any]) -> None:
    """Log a request metric record. Awaitable so it can be fired as a task."""
    _emit("request_metrics", metrics)


async def emit_alert(event: str, **fields: Any) -> None:
    """Log a metric alert (e.g. a provider fallback event) at WARNING level."""
    record = {"kind": "alert", "event": event, "service": settings.app_name, **fields}
    logger.warning(json.dumps(record, default=str))
