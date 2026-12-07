"""Typed data models shared by retrieval, workflow, and output layers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    """A document passage returned by the local retrieval index."""

    chunk_id: str
    doc_id: str
    section: str
    content: str
    score: float = Field(ge=0.0, le=1.0)


class AgentResponse(BaseModel):
    """Structured answer produced by either an LLM or the offline fallback."""

    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool = False


class TraceEvent(BaseModel):
    """One observable event in a workflow execution."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    node: str
    event: str
    latency_ms: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    details: dict[str, Any] = Field(default_factory=dict)


class AgentState(TypedDict, total=False):
    """State carried between LangGraph nodes."""

    query: str
    retrieved_chunks: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    draft_answer: dict[str, Any] | None
    citations: list[str]
    confidence_score: float
    needs_human_review: bool
    retry_count: int
    trace_log: list[dict[str, Any]]
    max_retries: int
    top_k: int
    base_top_k: int
    original_query: str
    retrieval_query: str
    refinement_instructions: str
    guardrail_reason: str
    unsupported_claim: bool
    final_answer: str
    next_step: Literal["retry", "review", "done"]
    interactive_review: bool
    human_review_status: Literal["not_needed", "pending", "resolved"]
    human_review_response: str


class StrictAgentResponse(AgentResponse):
    """Strict version used to reject unexpected keys in model JSON."""

    model_config = ConfigDict(extra="forbid")
