"""LangGraph workflow for grounded requirement analysis and review escalation."""

from __future__ import annotations

import os
import sys
import time
import uuid
from typing import Any, Callable, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from src.agent import refine_query
from src.llm import generate_response
from src.logger import append_trace
from src.rag import RequirementRetriever
from src.schemas import AgentResponse, AgentState
from src.tools import validate_json_output

LOW_OFFLINE_CONFIDENCE_THRESHOLD = 0.2
LOW_MODEL_CONFIDENCE_THRESHOLD = 0.5


def _trace(
    state: AgentState,
    node: str,
    event: str,
    *,
    started: float | None = None,
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    elapsed = (time.perf_counter() - started) * 1000 if started is not None else None
    return append_trace(
        list(state.get("trace_log", [])),
        node=node,
        event=event,
        retry_count=state.get("retry_count", 0),
        latency_ms=elapsed,
        details=details,
    )


def build_graph(
    retriever: RequirementRetriever,
    *,
    max_retries: int = 2,
    top_k: int = 4,
):
    """Create and compile the stateful LangGraph requirement workflow."""

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        current_k = min(
            state.get("base_top_k", top_k) + state.get("retry_count", 0), 10
        )
        retrieval_query = state.get("retrieval_query", state["query"])
        chunks = [
            item.model_dump()
            for item in retriever.search(retrieval_query, top_k=current_k)
        ]
        return {
            "retrieved_chunks": chunks,
            "top_k": current_k,
            "trace_log": _trace(
                state,
                "retrieve_node",
                "retrieved",
                started=started,
                details={
                    "result_count": len(chunks),
                    "top_k": current_k,
                    "retrieval_query": retrieval_query,
                    "refinement_instructions": state.get(
                        "refinement_instructions", ""
                    ),
                },
            ),
        }

    def reason_and_act_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        context = list(state.get("retrieved_chunks", []))
        tool_results = list(state.get("tool_results", []))
        try:
            response, invoked_tools = generate_response(
                state["query"],
                context,
                retriever,
                top_k=state.get("top_k", top_k),
                refinement_instructions=state.get("refinement_instructions", ""),
            )
            tool_results.extend(invoked_tools)
            draft = response.model_dump()
            message = "draft_created"
        except (ValidationError, ValueError, RuntimeError) as exc:
            draft = None
            message = "draft_invalid"
            tool_results.append({"tool": "reasoning", "error": str(exc)})
        trace = _trace(
            state,
            "reason_and_act_node",
            message,
            started=started,
            details={
                "provider": (
                    "openai"
                    if os.getenv("OPENAI_API_KEY", "").strip()
                    else "anthropic"
                    if os.getenv("ANTHROPIC_API_KEY", "").strip()
                    else "offline"
                ),
                "tools_invoked": [item.get("tool") for item in tool_results],
            },
        )
        return {
            "draft_answer": draft,
            "tool_results": tool_results,
            "trace_log": trace,
        }

    def verify_guardrails_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        draft = state.get("draft_answer")
        retrieved_ids = {
            str(chunk["chunk_id"]) for chunk in state.get("retrieved_chunks", [])
        }
        reasons: list[str] = []
        unsupported_claim = False
        response: AgentResponse | None = None
        if draft is None:
            reasons.append("No valid structured response was produced.")
        else:
            validation = validate_json_output(draft)
            if not validation["valid"]:
                reasons.append("The response did not match the required JSON schema.")
            else:
                response = AgentResponse.model_validate(validation["data"])
                invalid_citations = set(response.citations) - retrieved_ids
                if invalid_citations:
                    reasons.append("The response cited chunks not present in retrieval.")
                    unsupported_claim = True
                if (
                    response.answer.strip()
                    and not response.citations
                    and not response.needs_human_review
                ):
                    reasons.append("The response contains a claim without citations.")
                    unsupported_claim = True
        if not state.get("retrieved_chunks"):
            reasons.append("No requirement evidence was retrieved.")
        threshold = (
            LOW_MODEL_CONFIDENCE_THRESHOLD
            if os.getenv("OPENAI_API_KEY", "").strip()
            or os.getenv("ANTHROPIC_API_KEY", "").strip()
            else LOW_OFFLINE_CONFIDENCE_THRESHOLD
        )
        if response is not None and response.confidence < threshold:
            reasons.append(
                f"Response confidence is below the {threshold} review threshold."
            )

        review = bool(reasons) or bool(response and response.needs_human_review)
        guardrail_reason = "; ".join(reasons)
        updated_draft = response.model_dump() if response else draft
        if response and review:
            updated_draft["needs_human_review"] = True
        trace = _trace(
            state,
            "verify_guardrails_node",
            "guardrails_checked",
            started=started,
            details={
                "passed": not review,
                "reasons": reasons,
                "citation_count": len(response.citations) if response else 0,
                "confidence_threshold": threshold,
            },
        )
        return {
            "draft_answer": updated_draft,
            "citations": response.citations if response else [],
            "confidence_score": response.confidence if response else 0.0,
            "needs_human_review": review,
            "guardrail_reason": guardrail_reason,
            "unsupported_claim": unsupported_claim,
            "trace_log": trace,
        }

    def retry_or_escalate_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        count = state.get("retry_count", 0)
        must_review = state.get("needs_human_review", False)
        can_retry = must_review and not state.get("unsupported_claim", False)
        if can_retry and count < state.get("max_retries", max_retries):
            count += 1
            event = "retry_scheduled"
            decision = "retry"
        elif must_review:
            event = "review_escalated"
            decision = "review"
        else:
            event = "completed"
            decision = "done"
        update: dict[str, Any] = {
            "retry_count": count,
            "next_step": decision,
            "trace_log": _trace(
                state,
                "retry_or_escalate_node",
                event,
                started=started,
                details={
                    "decision": decision,
                    "max_retries": state.get("max_retries", max_retries),
                    "reason": state.get("guardrail_reason", ""),
                },
            ),
        }
        if decision == "retry":
            retrieval_query, instructions = refine_query(
                state.get("original_query", state["query"]),
                state.get("retrieval_query", state["query"]),
                guardrail_reason=state.get("guardrail_reason", ""),
                retry_count=count,
            )
            update["retrieval_query"] = retrieval_query
            update["refinement_instructions"] = instructions
            update["trace_log"][-1]["details"].update(
                {
                    "refined_query": retrieval_query,
                    "refinement_instructions": instructions,
                    "next_top_k": min(state.get("base_top_k", top_k) + count, 10),
                }
            )
        return update

    def review_checkpoint_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        answer = state.get("draft_answer")
        if not answer:
            answer = {
                "answer": (
                    "This request requires human review because a grounded response "
                    "could not be produced."
                ),
                "citations": [],
                "confidence": 0.0,
                "needs_human_review": True,
            }
        else:
            answer = dict(answer)
            answer["needs_human_review"] = True
        review_response = ""
        if state.get("interactive_review", False):
            review_response = interrupt(
                {
                    "question": state["query"],
                    "draft_answer": answer,
                    "reason": state.get("guardrail_reason", ""),
                    "instructions": (
                        "Type approve to accept the draft, enter replacement answer "
                        "text, or press Enter to leave review pending."
                    ),
                }
            )
            if not isinstance(review_response, str):
                raise TypeError("Human review response must be text")
            review_response = review_response.strip()
            if review_response.lower() in {"approve", "approved", "accept"}:
                answer["needs_human_review"] = False
                event = "human_review_approved"
                final_answer = str(answer["answer"])
                citations = list(answer.get("citations", []))
                status = "resolved"
            elif review_response:
                answer["answer"] = review_response
                answer["citations"] = []
                answer["needs_human_review"] = False
                event = "human_review_corrected"
                final_answer = review_response
                citations = []
                status = "resolved"
            else:
                event = "human_review_pending"
                final_answer = str(answer["answer"])
                citations = list(answer.get("citations", []))
                status = "pending"
        else:
            event = "human_review_required"
            final_answer = str(answer["answer"])
            citations = list(answer.get("citations", []))
            status = "pending"
        return {
            "draft_answer": answer,
            "citations": citations,
            "needs_human_review": status == "pending",
            "human_review_status": status,
            "human_review_response": review_response,
            "final_answer": final_answer,
            "trace_log": _trace(
                state,
                "review_checkpoint_node",
                event,
                started=started,
                details={
                    "reason": state.get("guardrail_reason", ""),
                    "status": status,
                },
            ),
        }

    def finish_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        draft = state.get("draft_answer") or {}
        return {
            "final_answer": str(draft.get("answer", "")),
            "trace_log": _trace(
                state,
                "finish_node",
                "completed",
                started=started,
                details={"citation_count": len(state.get("citations", []))},
            ),
        }

    def route_after_retry(state: AgentState) -> Literal["retry", "review", "done"]:
        return state.get("next_step", "review")

    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve_node", retrieve_node)
    workflow.add_node("reason_and_act_node", reason_and_act_node)
    workflow.add_node("verify_guardrails_node", verify_guardrails_node)
    workflow.add_node("retry_or_escalate_node", retry_or_escalate_node)
    workflow.add_node("review_checkpoint_node", review_checkpoint_node)
    workflow.add_node("finish_node", finish_node)
    workflow.set_entry_point("retrieve_node")
    workflow.add_edge("retrieve_node", "reason_and_act_node")
    workflow.add_edge("reason_and_act_node", "verify_guardrails_node")
    workflow.add_edge("verify_guardrails_node", "retry_or_escalate_node")
    workflow.add_conditional_edges(
        "retry_or_escalate_node",
        route_after_retry,
        {
            "retry": "retrieve_node",
            "review": "review_checkpoint_node",
            "done": "finish_node",
        },
    )
    workflow.add_edge("review_checkpoint_node", END)
    workflow.add_edge("finish_node", END)
    return workflow.compile(checkpointer=MemorySaver())


def run_workflow(
    query: str,
    retriever: RequirementRetriever,
    *,
    max_retries: int | None = None,
    top_k: int | None = None,
    interactive_review: bool = False,
    review_callback: Callable[[dict[str, Any]], str] | None = None,
    thread_id: str | None = None,
) -> AgentState:
    """Execute the compiled workflow and return its final state."""
    retry_limit = (
        max_retries
        if max_retries is not None
        else int(os.getenv("DOCUFLOW_MAX_RETRIES", "2"))
    )
    result_limit = (
        top_k if top_k is not None else int(os.getenv("DOCUFLOW_TOP_K", "4"))
    )
    if retry_limit < 0:
        raise ValueError("max_retries must be non-negative")
    if result_limit < 1:
        raise ValueError("top_k must be greater than zero")
    graph = build_graph(retriever, max_retries=retry_limit, top_k=result_limit)
    initial_state: AgentState = {
        "query": query,
        "original_query": query,
        "retrieval_query": query,
        "refinement_instructions": "",
        "retrieved_chunks": [],
        "tool_results": [],
        "draft_answer": None,
        "citations": [],
        "confidence_score": 0.0,
        "needs_human_review": False,
        "retry_count": 0,
        "trace_log": [],
        "max_retries": retry_limit,
        "top_k": result_limit,
        "base_top_k": result_limit,
        "interactive_review": interactive_review,
        "human_review_status": "not_needed",
        "human_review_response": "",
    }
    config = {
        "configurable": {"thread_id": thread_id or uuid.uuid4().hex}
    }

    def invoke_until_pause(command: Any) -> AgentState:
        interrupts = ()
        for update in graph.stream(command, config, stream_mode="updates"):
            if "__interrupt__" in update:
                interrupts = update["__interrupt__"]
        result = dict(graph.get_state(config).values)
        if interrupts:
            result["__interrupt__"] = interrupts
        return result

    result = invoke_until_pause(initial_state)
    while result.get("__interrupt__"):
        if not interactive_review:
            break
        interrupt_value = result["__interrupt__"][0].value
        if review_callback is None:
            prompt = (
                f"\nHuman review required: {interrupt_value['reason']}\n"
                f"Question: {interrupt_value['question']}\n"
                f"Draft: {interrupt_value['draft_answer']['answer']}\n"
                f"{interrupt_value['instructions']}\n> "
            )
            try:
                print(prompt, file=sys.stderr, end="")
                review_response = input()
            except EOFError:
                review_response = ""
        else:
            review_response = review_callback(interrupt_value)
        result = invoke_until_pause(Command(resume=review_response))
    return result
