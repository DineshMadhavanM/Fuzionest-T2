"""
Agent 1 – Answerer Module (answerer.py)

Generates clear, evidence-grounded answers to user questions using ONLY the
three retrieved policy document chunks and the Groq chat API. Supports
revising its answer based on feedback from Agent 2 (Checker).
"""

from __future__ import annotations

import os
from typing import List, Optional

from groq import APIError, AuthenticationError, Groq, RateLimitError

from src.retriever import RetrievedChunk

INSUFFICIENT_INFO_MESSAGE = (
    "The provided HR policy document does not contain sufficient information "
    "to answer this question."
)

ANSWERER_SYSTEM_PROMPT = """SYSTEM ROLE:
You are an HR Policy Answering Agent. Answer questions exclusively using the provided policy document context.

RULES:
- Do not use outside knowledge.
- Do not assume missing policy details.
- Include page or section citations (e.g., Page 2, Section: Earned Leave).
- If the context does not contain the answer, clearly state: "The provided HR policy document does not contain sufficient information to answer this question."
- Keep answers simple and understandable."""


def format_retrieved_context(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into a readable context block with page/section labels."""
    if not chunks:
        return "No relevant policy chunks were retrieved."

    parts: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Chunk {idx} | Document: {chunk.document_name} | "
            f"Page: {chunk.page_number} | Section: {chunk.section_name}]\n"
            f"{chunk.text}"
        )
    return "\n\n".join(parts)


class AnswererAgent:
    """Agent 1: Generates and revises answers grounded strictly in retrieved policy chunks."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        resolved_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "your_groq_api_key_here":
            raise ValueError(
                "Missing GROQ_API_KEY. Please set a valid GROQ_API_KEY in your .env file."
            )

        self.model_name = (
            model_name or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        ).strip()
        self.client = Groq(api_key=resolved_key)

    def generate_answer(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        previous_answer: Optional[str] = None,
        checker_feedback: Optional[str] = None,
    ) -> str:
        """
        Generate an initial answer or revise a previous answer using Checker feedback.
        """
        if not chunks:
            return INSUFFICIENT_INFO_MESSAGE

        context_text = format_retrieved_context(chunks)

        if previous_answer and checker_feedback:
            user_prompt = (
                f"RETRIEVED POLICY CONTEXT:\n{context_text}\n\n"
                f"USER QUESTION:\n{question}\n\n"
                f"YOUR PREVIOUS ANSWER:\n{previous_answer}\n\n"
                f"CHECKER FEEDBACK TO ADDRESS:\n{checker_feedback}\n\n"
                "Revise your answer so that EVERY factual statement is strictly supported by "
                "the retrieved policy context and includes accurate page or section citations. "
                "Remove any unsupported claims. If the context does not contain the answer, "
                f'respond with: "{INSUFFICIENT_INFO_MESSAGE}"'
            )
        else:
            user_prompt = (
                f"RETRIEVED POLICY CONTEXT:\n{context_text}\n\n"
                f"USER QUESTION:\n{question}\n\n"
                "Provide a clear, accurate answer using ONLY the retrieved policy context above. "
                "Cite the page number and section for every supporting detail. "
                "If the context does not contain the answer, respond with: "
                f'"{INSUFFICIENT_INFO_MESSAGE}"'
            )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": ANSWERER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )
        except AuthenticationError as exc:
            raise RuntimeError(
                "Groq API authentication failed. Please verify your GROQ_API_KEY in .env."
            ) from exc
        except RateLimitError as exc:
            raise RuntimeError(
                "Groq API rate limit reached. Please wait a moment and try again."
            ) from exc
        except APIError as exc:
            raise RuntimeError(f"Groq API error while generating answer: {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"Unexpected error calling Groq API: {exc}") from exc

        if not response or not response.choices:
            raise RuntimeError("Unexpected empty response from Groq API (Answerer).")

        content = response.choices[0].message.content
        if not content or not content.strip():
            raise RuntimeError("Groq API returned blank answer text (Answerer).")

        return content.strip()
