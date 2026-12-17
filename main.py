"""
Two-Agent RAG Policy Assistant – Main CLI Application (main.py)

Orchestrates:
1. PDF ingestion and chunking (PyMuPDF)
2. Local embedding generation (sentence-transformers/all-MiniLM-L6-v2)
3. Persistent semantic retrieval in ChromaDB (top 3 chunks)
4. Two-agent answering & verification loop using Groq API:
   - Agent 1 (Answerer) generates an answer grounded in retrieved chunks
   - Agent 2 (Checker) audits every statement against the same chunks
   - Up to 2 revision rounds if verification fails
"""

from __future__ import annotations

import glob
import os
import sys
from typing import List

from dotenv import load_dotenv

from src.answerer import INSUFFICIENT_INFO_MESSAGE, AnswererAgent
from src.checker import CheckerAgent, VerificationResult
from src.embeddings import EmbeddingModel
from src.ingestion import load_and_chunk_pdf
from src.retriever import PolicyRetriever, RetrievedChunk

MAX_REVISION_ROUNDS = 2


def resolve_pdf_path(base_dir: str) -> str:
    """Resolve the policy PDF path from POLICY_PDF_PATH or the data/ directory."""
    env_path = os.getenv("POLICY_PDF_PATH", "").strip()
    if env_path:
        return env_path if os.path.isabs(env_path) else os.path.join(base_dir, env_path)

    default_path = os.path.join(base_dir, "data", "leave_policy.pdf")
    if os.path.exists(default_path):
        return default_path

    data_pdfs = sorted(glob.glob(os.path.join(base_dir, "data", "*.pdf")))
    if data_pdfs:
        return data_pdfs[0]

    return default_path


def print_retrieved_chunks(chunks: List[RetrievedChunk]) -> None:
    """Display retrieved chunk metadata and short previews in the terminal."""
    print("\nRETRIEVED CONTEXT:")
    if not chunks:
        print("  - No matching chunks found in ChromaDB.")
        return

    for idx, chunk in enumerate(chunks, start=1):
        preview = chunk.text[:140].replace("\n", " ")
        if len(chunk.text) > 140:
            preview += "..."
        print(
            f"  - Chunk {idx} – Page {chunk.page_number} "
            f"(Section: {chunk.section_name}) | {preview}"
        )


def print_checker_report(verification: VerificationResult) -> None:
    """Print Agent 2's structured verification result clearly."""
    print("\nAGENT 2 – CHECKER:")
    print(f"Verification Status: {verification.verification_status}")

    if verification.supported_statements:
        print("Supported Statements:")
        for stmt in verification.supported_statements:
            print(f"  + {stmt}")

    if verification.unsupported_statements:
        print("Unsupported Claim(s):")
        for claim in verification.unsupported_statements:
            print(f"  - {claim}")

    if verification.missing_or_incorrect_citations:
        print("Missing or Incorrect Citations:")
        for citation in verification.missing_or_incorrect_citations:
            print(f"  ! {citation}")

    print(f"Feedback:\n{verification.feedback}")


def print_sources(chunks: List[RetrievedChunk]) -> None:
    """Print unique document/page/section citations from the retrieved chunks."""
    if not chunks:
        return
    print("\nSOURCES:")
    seen = set()
    for chunk in chunks:
        key = (chunk.document_name, chunk.page_number, chunk.section_name)
        if key not in seen:
            seen.add(key)
            print(
                f"  - {chunk.document_name}, Page {chunk.page_number} "
                f"(Section: {chunk.section_name})"
            )


def process_question(
    question: str,
    retriever: PolicyRetriever,
    answerer: AnswererAgent,
    checker: CheckerAgent,
) -> None:
    """Run the full retrieval + two-agent verification + revision loop for one question."""
    print("\n" + "=" * 70)
    print(f"USER QUESTION:\n{question}")

    # STEP 2: Retrieve top 3 relevant chunks from ChromaDB
    chunks = retriever.retrieve(question, top_k=3)
    print_retrieved_chunks(chunks)

    if not chunks:
        print("\nFINAL ANSWER:")
        print(INSUFFICIENT_INFO_MESSAGE)
        print("=" * 70)
        return

    # STEP 3: Agent 1 generates the initial answer (does not count as a revision round)
    current_answer = answerer.generate_answer(question=question, chunks=chunks)
    print(f"\nAGENT 1 – ANSWERER:\n{current_answer}")

    # STEP 4: Agent 2 verifies every statement against the same retrieved chunks
    verification = checker.verify_answer(
        question=question,
        answer=current_answer,
        chunks=chunks,
    )
    print_checker_report(verification)

    # STEP 5–7: Revision loop (maximum 2 rounds)
    revision_round = 0
    while (
        verification.verification_status == "FAIL"
        and revision_round < MAX_REVISION_ROUNDS
    ):
        revision_round += 1
        print(f"\n--- Revision Round {revision_round} of {MAX_REVISION_ROUNDS} ---")

        current_answer = answerer.generate_answer(
            question=question,
            chunks=chunks,
            previous_answer=current_answer,
            checker_feedback=verification.feedback,
        )
        print(f"\nAGENT 1 – REVISED ANSWER (Round {revision_round}):\n{current_answer}")

        verification = checker.verify_answer(
            question=question,
            answer=current_answer,
            chunks=chunks,
        )
        print_checker_report(verification)

    # STEP 8: Display final answer and verification outcome
    print("\n" + "-" * 70)
    if verification.verification_status == "PASS":
        print("FINAL ANSWER (Verified by Checker):")
        print(current_answer)
        print_sources(chunks)
    else:
        print("FINAL ANSWER (UNVERIFIED – Checker returned FAIL after 2 revision rounds):")
        print(current_answer)
        if verification.unsupported_statements:
            print("\nREMAINING UNSUPPORTED CLAIMS (Not Verified):")
            for claim in verification.unsupported_statements:
                print(f"  - {claim}")
        if verification.missing_or_incorrect_citations:
            print("\nREMAINING CITATION ISSUES:")
            for issue in verification.missing_or_incorrect_citations:
                print(f"  ! {issue}")
        print_sources(chunks)
    print("=" * 70)


def main() -> int:
    """Initialize components and run the interactive CLI loop."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(base_dir, ".env"))

    print("=" * 70)
    print("  Two-Agent RAG Policy Assistant (Fuzionest Internship Task 2)")
    print("=" * 70)

    # Validate Groq API configuration without exposing the key
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key or groq_key == "your_groq_api_key_here":
        print(
            "\n[ERROR] GROQ_API_KEY is missing or still set to the placeholder.\n"
            "Please add your valid Groq API key to the .env file and restart."
        )
        return 1

    pdf_path = resolve_pdf_path(base_dir)
    chroma_dir = os.path.join(base_dir, "chroma_db")

    try:
        print(f"\n[1/4] Loading and chunking policy PDF: {os.path.basename(pdf_path)}")
        chunks, summary = load_and_chunk_pdf(pdf_path, chunk_size=500, overlap=100)
        print(
            f"      Document: {summary['document_name']} | "
            f"Pages: {summary['total_pages']} | Chunks: {summary['total_chunks']}"
        )
        if summary["empty_pages"]:
            print(f"      Note: Skipped empty page(s): {summary['empty_pages']}")

        print("[2/4] Loading embedding model (sentence-transformers/all-MiniLM-L6-v2)...")
        embedding_model = EmbeddingModel()

        print(f"[3/4] Initializing ChromaDB at '{chroma_dir}'...")
        retriever = PolicyRetriever(
            embedding_model=embedding_model,
            persist_directory=chroma_dir,
        )
        inserted = retriever.index_chunks(chunks)
        if inserted > 0:
            print(f"      Indexed {inserted} new chunk(s) into ChromaDB.")
        else:
            print("      Existing chunks loaded from ChromaDB (no duplicates added).")

        print("[4/4] Initializing Agent 1 (Answerer) and Agent 2 (Checker)...")
        answerer = AnswererAgent()
        checker = CheckerAgent()
        print(f"      Using Groq model: {answerer.model_name}")
    except Exception as exc:
        print(f"\n[ERROR] Startup failed: {exc}")
        return 1

    print("\nSystem ready! Ask any question about the HR leave policy.")
    print("Type 'exit' or 'quit' to close the application.\n")

    while True:
        try:
            question = input("Ask a question > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Two-Agent RAG Policy Assistant. Goodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting Two-Agent RAG Policy Assistant. Goodbye!")
            break

        try:
            process_question(question, retriever, answerer, checker)
        except Exception as exc:
            print(f"\n[ERROR] Could not process question: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
