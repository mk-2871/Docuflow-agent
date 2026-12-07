"""Provider adapters for optional OpenAI and Anthropic tool-calling."""

from __future__ import annotations

import json
import os
from typing import Any

from src.agent import synthesize_offline_response
from src.rag import RequirementRetriever
from src.schemas import StrictAgentResponse
from src.tools import lookup_requirement_rule, validate_json_output

SYSTEM_PROMPT = """You analyze enterprise requirement documents.
Use only the supplied document evidence. Do not invent policy details. If the evidence
does not answer the question, say so and request human review. Return JSON with exactly
these keys: answer (string), citations (array of retrieved chunk IDs), confidence
(number from 0 to 1), needs_human_review (boolean). Cite every material claim.
Follow any retry instructions while keeping the original question in scope.
You may call lookup_requirement_rule to find additional evidence and
validate_json_output to validate your proposed structured response."""

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_requirement_rule",
            "description": "Retrieve requirement passages relevant to a question.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_json_output",
            "description": "Validate proposed response JSON against the required schema.",
            "parameters": {"type": "object", "properties": {"payload": {"type": "object"}}},
        },
    },
]

ANTHROPIC_TOOLS = [
    {
        "name": "lookup_requirement_rule",
        "description": "Retrieve requirement passages relevant to a question.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "validate_json_output",
        "description": "Validate proposed response JSON against the required schema.",
        "input_schema": {
            "type": "object",
            "properties": {"payload": {"type": "object"}},
            "required": ["payload"],
        },
    },
]


def _invoke_tool(
    name: str,
    arguments: dict[str, Any],
    retriever: RequirementRetriever,
    *,
    top_k: int,
) -> dict[str, Any]:
    if name == "lookup_requirement_rule":
        return lookup_requirement_rule(
            str(arguments.get("query", "")), retriever, top_k=top_k
        )
    if name == "validate_json_output":
        return validate_json_output(arguments.get("payload", {}))
    return {"error": f"Unknown tool: {name}"}


def _openai_response(
    query: str,
    contexts: list[dict[str, Any]],
    retriever: RequirementRetriever,
    *,
    model: str,
    top_k: int,
    refinement_instructions: str,
) -> tuple[StrictAgentResponse, list[dict[str, Any]]]:
    from openai import OpenAI

    client = OpenAI()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": query,
                    "evidence": contexts,
                    "refinement_instructions": refinement_instructions,
                }
            ),
        },
    ]
    tool_results: list[dict[str, Any]] = []
    for _ in range(5):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=OPENAI_TOOLS,
            tool_choice="auto",
            response_format={"type": "json_object"},
        )
        message = response.choices[0].message
        if not message.tool_calls:
            if not message.content:
                raise ValueError("OpenAI returned an empty structured response")
            return StrictAgentResponse.model_validate_json(message.content), tool_results
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            arguments = json.loads(call.function.arguments)
            result = _invoke_tool(
                call.function.name, arguments, retriever, top_k=top_k
            )
            tool_results.append(
                {"tool": call.function.name, "arguments": arguments, "result": result}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                }
            )
    raise RuntimeError("OpenAI exceeded the tool-call round limit")


def _anthropic_response(
    query: str,
    contexts: list[dict[str, Any]],
    retriever: RequirementRetriever,
    *,
    model: str,
    top_k: int,
    refinement_instructions: str,
) -> tuple[StrictAgentResponse, list[dict[str, Any]]]:
    import anthropic

    client = anthropic.Anthropic()
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": query,
                    "evidence": contexts,
                    "refinement_instructions": refinement_instructions,
                }
            ),
        }
    ]
    tool_results: list[dict[str, Any]] = []
    for _ in range(5):
        response = client.messages.create(
            model=model,
            max_tokens=1200,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=ANTHROPIC_TOOLS,
        )
        tool_uses = [block for block in response.content if block.type == "tool_use"]
        if not tool_uses:
            text = next(
                (block.text for block in response.content if block.type == "text"), ""
            )
            return StrictAgentResponse.model_validate_json(text), tool_results
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for call in tool_uses:
            result = _invoke_tool(
                call.name, call.input, retriever, top_k=top_k
            )
            tool_results.append(
                {"tool": call.name, "arguments": call.input, "result": result}
            )
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": json.dumps(result),
                }
            )
        messages.append({"role": "user", "content": results})
    raise RuntimeError("Anthropic exceeded the tool-call round limit")


def generate_response(
    query: str,
    contexts: list[dict[str, Any]],
    retriever: RequirementRetriever,
    *,
    top_k: int,
    refinement_instructions: str = "",
) -> tuple[StrictAgentResponse, list[dict[str, Any]]]:
    """Call the configured provider, or return an offline evidence-only draft."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if openai_key:
        return _openai_response(
            query,
            contexts,
            retriever,
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            top_k=top_k,
            refinement_instructions=refinement_instructions,
        )
    if anthropic_key:
        return _anthropic_response(
            query,
            contexts,
            retriever,
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            top_k=top_k,
            refinement_instructions=refinement_instructions,
        )
    return synthesize_offline_response(query, contexts), []
