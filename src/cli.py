"""Command-line entry point for asking questions about requirement documents."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv

from src.rag import RequirementRetriever

with warnings.catch_warnings(record=True) as import_warnings:
    warnings.simplefilter("always")
    from src.graph import run_workflow

for warning in import_warnings:
    if (
        warning.category.__name__ == "LangChainPendingDeprecationWarning"
        and str(warning.message).startswith(
            "The default value of `allowed_objects` will change"
        )
    ):
        continue
    warnings.warn(warning.message, warning.category, stacklevel=2)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Analyze requirement documents with grounded citations."
    )
    parser.add_argument("query", help="Question about the indexed requirements")
    parser.add_argument(
        "--docs",
        default=os.getenv("DOCUFLOW_DOCS_DIR", "sample_docs"),
        help="Directory containing .txt and .md requirements",
    )
    review_mode = parser.add_mutually_exclusive_group()
    review_mode.add_argument(
        "--interactive-review",
        action="store_true",
        help="Pause for approval or a correction when human review is required",
    )
    review_mode.add_argument(
        "--auto",
        action="store_true",
        help="Never prompt for human review (default for non-interactive terminals)",
    )
    args = parser.parse_args()
    retriever = RequirementRetriever(
        Path(args.docs),
        chunk_size=int(os.getenv("DOCUFLOW_CHUNK_SIZE", "180")),
        overlap=int(os.getenv("DOCUFLOW_CHUNK_OVERLAP", "35")),
    )
    interactive_review = args.interactive_review or (
        not args.auto and sys.stdin.isatty()
    )
    result = run_workflow(
        args.query,
        retriever,
        interactive_review=interactive_review,
    )
    print(
        json.dumps(
            {
                "answer": result.get("final_answer", ""),
                "citations": result.get("citations", []),
                "confidence": result.get("confidence_score", 0.0),
                "needs_human_review": result.get("needs_human_review", True),
                "human_review_status": result.get("human_review_status", "pending"),
                "human_review_response": result.get("human_review_response", ""),
                "retry_count": result.get("retry_count", 0),
                "trace_log": result.get("trace_log", []),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
