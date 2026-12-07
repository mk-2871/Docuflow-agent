"""Agent tools for requirement lookup and output validation."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from src.rag import RequirementRetriever
from src.schemas import StrictAgentResponse


def lookup_requirement_rule(
    query: str, retriever: RequirementRetriever, *, top_k: int = 3
) -> dict[str, Any]:
    """Find source passages relevant to a rule or requirement question."""
    matches = retriever.search(query, top_k=top_k)
    return {"matches": [match.model_dump() for match in matches]}


def validate_json_output(payload: str | dict[str, Any]) -> dict[str, Any]:
    """Validate an agent response against the strict output schema."""
    try:
        response = (
            StrictAgentResponse.model_validate_json(payload)
            if isinstance(payload, str)
            else StrictAgentResponse.model_validate(payload)
        )
    except (ValidationError, ValueError, TypeError) as exc:
        return {"valid": False, "error": str(exc)}
    return {"valid": True, "data": response.model_dump()}
