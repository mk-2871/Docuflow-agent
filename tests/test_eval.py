from __future__ import annotations

import json
from types import SimpleNamespace
from pathlib import Path

from src.agent import refine_query
from src.graph import run_workflow
from src.rag import RequirementRetriever, chunk_text
from src.schemas import StrictAgentResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = PROJECT_ROOT / "sample_docs"


def test_chunking_and_retrieval_find_known_requirement_facts() -> None:
    chunks = chunk_text(
        "SECTION 1 - Limits\nThe building limit is $5,000,000 per location.",
        doc_id="limits",
        chunk_size=8,
        overlap=2,
    )
    assert chunks
    assert chunks[0]["section"] == "Limits"
    assert chunks[0]["chunk_id"].startswith("limits::chunk-")

    retriever = RequirementRetriever(SAMPLE_DOCS, embedding_provider="tfidf")
    matches = retriever.search("What is the standard building limit?", top_k=3)
    assert matches
    assert any("$5,000,000" in match.content for match in matches)
    assert matches[0].score > 0


def test_offline_response_is_structured_and_citations_are_grounded(
    monkeypatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    retriever = RequirementRetriever(SAMPLE_DOCS, embedding_provider="tfidf")
    result = run_workflow("What is the standard building limit?", retriever)
    response = StrictAgentResponse.model_validate(result["draft_answer"])
    retrieved_ids = {chunk["chunk_id"] for chunk in result["retrieved_chunks"]}

    assert response.citations
    assert set(response.citations) <= retrieved_ids
    assert response.needs_human_review is False
    assert json.loads(response.model_dump_json())["answer"]
    assert "Relevant requirement text:" not in response.answer
    assert "standard building limit" in response.answer.lower()
    assert all(citation in response.answer for citation in response.citations)


def test_dense_embeddings_preserve_chunk_metadata_and_fallback_offline(
    monkeypatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    offline = RequirementRetriever(SAMPLE_DOCS)
    assert offline.embedding_provider == "tfidf"
    assert offline.search("standard building limit", top_k=1)[0].doc_id

    class FakeEmbeddings:
        def create(self, *, model: str, input: list[str]):
            vectors = [
                SimpleNamespace(
                    index=index,
                    embedding=(
                        [1.0, 0.0]
                        if "standard building limit" in text
                        else [0.0, 1.0]
                    ),
                )
                for index, text in enumerate(input)
            ]
            return SimpleNamespace(data=vectors)

    dense = RequirementRetriever(
        SAMPLE_DOCS,
        embedding_client=SimpleNamespace(embeddings=FakeEmbeddings()),
    )
    match = dense.search("standard building limit", top_k=1)[0]
    assert dense.embedding_provider == "openai"
    assert match.doc_id == "policy_config_spec"
    assert match.chunk_id.startswith("policy_config_spec::chunk-")
    assert match.section == "Coverage limits"
    assert 0 <= match.score <= 1


def test_dense_embedding_api_failure_falls_back_to_tfidf(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class OfflineEmbeddings:
        def create(self, *, model: str, input: list[str]):
            raise OSError("Embedding endpoint is unavailable")

    retriever = RequirementRetriever(
        SAMPLE_DOCS,
        embedding_client=SimpleNamespace(embeddings=OfflineEmbeddings()),
    )
    assert retriever.embedding_provider == "tfidf"
    assert retriever.search("standard building limit", top_k=1)


def test_out_of_scope_question_escalates_without_fabricating(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    retriever = RequirementRetriever(SAMPLE_DOCS, embedding_provider="tfidf")
    result = run_workflow("What is the current weather on Mars?", retriever)

    assert result["needs_human_review"] is True
    assert result["human_review_status"] == "pending"
    assert result["citations"] == []
    assert "do not provide evidence" in result["final_answer"].lower()


def test_retry_cap_is_enforced_for_unanswerable_questions(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    retriever = RequirementRetriever(SAMPLE_DOCS, embedding_provider="tfidf")
    max_retries = 2
    result = run_workflow(
        "Explain the lunar mineral market forecast for 2045.",
        retriever,
        max_retries=max_retries,
    )

    retries = [
        event
        for event in result["trace_log"]
        if event["node"] == "retry_or_escalate_node"
        and event["event"] == "retry_scheduled"
    ]
    assert result["needs_human_review"] is True
    assert result["retry_count"] == max_retries
    assert len(retries) == max_retries
    assert len(result["trace_log"]) < 30
    assert (
        retries[0]["details"]["refined_query"]
        != "Explain the lunar mineral market forecast for 2045."
    )
    assert retries[0]["details"]["refinement_instructions"]
    retrieval_events = [
        event
        for event in result["trace_log"]
        if event["node"] == "retrieve_node"
    ]
    assert (
        retrieval_events[1]["details"]["retrieval_query"]
        == retries[0]["details"]["refined_query"]
    )
    assert (
        retrieval_events[1]["details"]["top_k"]
        > retrieval_events[0]["details"]["top_k"]
    )
    assert result["retrieval_query"] == retries[-1]["details"]["refined_query"]
    assert result["refinement_instructions"]


def test_refine_query_expands_requirement_terms() -> None:
    query, instructions = refine_query(
        "What is the standard building limit?",
        "What is the standard building limit?",
        guardrail_reason="Response confidence is low.",
        retry_count=1,
    )

    assert "property" in query
    assert "maximum" in query
    assert "per location" in query
    assert "Retry 1" in instructions
    assert "cite only retrieved evidence" in instructions


def test_interactive_review_resumes_graph_with_human_correction(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    retriever = RequirementRetriever(SAMPLE_DOCS, embedding_provider="tfidf")
    review_payloads = []

    def review(payload):
        review_payloads.append(payload)
        return "Human reviewer: this topic is not covered by the indexed policy."

    result = run_workflow(
        "What is the current weather on Mars?",
        retriever,
        max_retries=0,
        interactive_review=True,
        review_callback=review,
    )

    assert len(review_payloads) == 1
    assert review_payloads[0]["question"] == "What is the current weather on Mars?"
    assert result["human_review_status"] == "resolved"
    assert result["needs_human_review"] is False
    assert result["final_answer"].startswith("Human reviewer:")
    assert result["citations"] == []
    assert any(
        event["event"] == "human_review_corrected" for event in result["trace_log"]
    )
