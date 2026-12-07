"""Grounded offline response synthesis and retry-query refinement helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Callable

from src.schemas import AgentState, StrictAgentResponse

if TYPE_CHECKING:
    from src.rag import RequirementRetriever

WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}
TERM_EXPANSIONS = {
    "address": ("location", "property address", "physical address"),
    "application": ("submission", "required data", "application fields"),
    "approval": ("underwriter", "approval reference", "authorized approval"),
    "building": ("property", "structure", "location"),
    "coverage": ("insured", "building limit", "policy"),
    "deductible": ("retention", "deductible amount"),
    "eligibility": ("eligible", "qualify", "qualification"),
    "earthquake": ("earthquake coverage", "exclusion", "endorsement"),
    "field": ("required data", "application", "submission"),
    "flood": ("flood coverage", "exclusion", "endorsement"),
    "include": ("required", "must include", "submission"),
    "inspection": ("fire protection", "inspection date", "verified"),
    "limit": ("maximum", "cap", "per location"),
    "required": ("mandatory", "must include", "application data"),
    "standard": ("base", "default"),
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in WORD_RE.findall(text.lower())
        if token not in STOP_WORDS and len(token) > 1
    }


def refine_query(
    original_query: str,
    previous_query: str,
    *,
    guardrail_reason: str,
    retry_count: int,
) -> tuple[str, str]:
    """Broaden retrieval terms and add explicit, evidence-focused retry guidance."""
    additions: list[str] = []
    seen = {token.lower() for token in WORD_RE.findall(previous_query)}
    for token in sorted(_tokens(original_query)):
        for expansion in TERM_EXPANSIONS.get(token, ()):
            normalized = expansion.lower()
            if normalized not in seen:
                additions.append(expansion)
                seen.add(normalized)
    if not additions:
        generic_terms = (
            ("requirement", "specification", "policy rule", "validation")
            if retry_count == 1
            else ("section", "exception", "required field", "approval")
        )
        additions.extend(generic_terms)

    refined_query = " ".join((previous_query, *additions)).strip()
    reason = guardrail_reason or "The initial evidence was insufficient."
    if "No requirement evidence" in reason:
        instruction = (
            "Broaden the search using the added synonyms. Look for an explicit "
            "requirement or an explicit statement that the topic is out of scope; "
            "do not infer facts from unrelated sections."
        )
    elif "confidence" in reason.lower() or "citation" in reason.lower():
        instruction = (
            "Focus on the specific unsupported or low-confidence part of the "
            "question. Prefer exact rules, conditions, exceptions, and approval "
            "requirements; cite only retrieved evidence."
        )
    else:
        instruction = (
            "Search for a more directly applicable requirement and any missing "
            "conditions or exceptions. Do not introduce claims absent from evidence."
        )
    instruction = (
        f"Retry {retry_count}: {instruction} Guardrail finding: {reason}"
    )
    return refined_query, instruction


def synthesize_offline_response(
    query: str, contexts: Sequence[dict[str, Any]]
) -> StrictAgentResponse:
    """Compose a concise answer from relevant evidence sentences and chunk IDs."""
    query_terms = _tokens(query)
    if not query_terms or not contexts:
        return _unanswered_response()

    candidates: list[tuple[float, float, str, str]] = []
    for chunk in contexts:
        content = str(chunk.get("content", "")).strip()
        section = str(chunk.get("section", "")).strip()
        section_prefix = re.compile(
            rf"^SECTION\s+\d+\s*[-:.]\s*{re.escape(section)}\s*",
            re.IGNORECASE,
        )
        content = section_prefix.sub("", content)
        for sentence in SENTENCE_RE.split(content):
            sentence = sentence.strip()
            sentence_terms = _tokens(sentence)
            if not sentence_terms:
                continue
            exact_matches = query_terms & sentence_terms
            alias_matches = {
                alias_token
                for term in sorted(query_terms)
                for expansion in TERM_EXPANSIONS.get(term, ())
                for alias_token in _tokens(expansion)
            } & sentence_terms
            relevance = (
                len(exact_matches) + 0.4 * len(alias_matches)
            ) / len(query_terms)
            if relevance >= 0.3:
                candidates.append(
                    (
                        relevance,
                        float(chunk.get("score", 0.0)),
                        sentence,
                        str(chunk["chunk_id"]),
                    )
                )

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: list[tuple[str, str]] = []
    selected_ids: set[str] = set()
    best_relevance = candidates[0][0] if candidates else 0.0
    for relevance, _, sentence, chunk_id in candidates:
        if relevance < best_relevance * 0.65 or chunk_id in selected_ids:
            continue
        selected.append((sentence, chunk_id))
        selected_ids.add(chunk_id)
        if len(selected) == 2:
            break
    if not selected:
        return _unanswered_response()

    answer_parts = [f"{sentence} [{chunk_id}]" for sentence, chunk_id in selected]
    cited_chunks = [
        chunk for chunk in contexts if chunk.get("chunk_id") in selected_ids
    ]
    return StrictAgentResponse(
        answer="Answer: " + " ".join(answer_parts),
        citations=[chunk_id for _, chunk_id in selected],
        confidence=max(float(chunk.get("score", 0.0)) for chunk in cited_chunks),
        needs_human_review=False,
    )


def _unanswered_response() -> StrictAgentResponse:
    return StrictAgentResponse(
        answer=(
            "The indexed requirements do not provide evidence to answer this "
            "question. Please refer it to a human reviewer."
        ),
        citations=[],
        confidence=0.0,
        needs_human_review=True,
    )


def build_agent(
    retriever: RequirementRetriever, *, max_retries: int = 2, top_k: int = 4
) -> Any:
    """Build the compiled requirement-analysis LangGraph."""
    from src.graph import build_graph

    return build_graph(retriever, max_retries=max_retries, top_k=top_k)


def run_agent(
    query: str,
    retriever: RequirementRetriever,
    *,
    max_retries: int | None = None,
    top_k: int | None = None,
    interactive_review: bool = False,
    review_callback: Callable[[dict[str, Any]], str] | None = None,
    thread_id: str | None = None,
) -> AgentState:
    """Run a requirement analysis through the LangGraph workflow."""
    from src.graph import run_workflow

    return run_workflow(
        query,
        retriever,
        max_retries=max_retries,
        top_k=top_k,
        interactive_review=interactive_review,
        review_callback=review_callback,
        thread_id=thread_id,
    )
