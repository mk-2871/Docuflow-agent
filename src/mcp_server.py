"""Local, unauthenticated MCP tools for searching and checking requirements."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from src.graph import run_workflow
from src.rag import RequirementRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

documents_path = Path(
    os.getenv("DOCUFLOW_DOCS_DIR", str(PROJECT_ROOT / "sample_docs"))
).expanduser()
if not documents_path.is_absolute():
    documents_path = PROJECT_ROOT / documents_path

retriever = RequirementRetriever(
    documents_path,
    chunk_size=int(os.getenv("DOCUFLOW_CHUNK_SIZE", "180")),
    overlap=int(os.getenv("DOCUFLOW_CHUNK_OVERLAP", "35")),
)

mcp = FastMCP("Docuflow Local Requirements")


@mcp.tool()
def search_requirements(query: str, top_k: int = 4) -> str:
    """Search local requirement documents and return cited passages with scores."""
    matches = retriever.search(query, top_k=top_k)
    return json.dumps([match.model_dump() for match in matches], indent=2)


@mcp.tool()
def analyze_requirements(question: str) -> str:
    """Answer from local requirement documents or flag the question for review."""
    result = run_workflow(question, retriever)
    return json.dumps(
        {
            "answer": result.get("final_answer", ""),
            "citations": result.get("citations", []),
            "confidence": result.get("confidence_score", 0.0),
            "needs_human_review": result.get("needs_human_review", True),
            "human_review_status": result.get("human_review_status", "pending"),
            "retry_count": result.get("retry_count", 0),
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
