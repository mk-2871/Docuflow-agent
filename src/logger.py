"""Small structured tracing helpers for graph and tool activity."""

from __future__ import annotations

from typing import Any

from src.schemas import TraceEvent


def append_trace(
    trace_log: list[dict[str, Any]],
    *,
    node: str,
    event: str,
    retry_count: int,
    latency_ms: float | None = None,
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Append a validated trace event and return the updated trace."""
    trace_log.append(
        TraceEvent(
            node=node,
            event=event,
            retry_count=retry_count,
            latency_ms=latency_ms,
            details=details or {},
        ).model_dump(mode="json")
    )
    return trace_log
