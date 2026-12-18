"""
Agent 2 – Checker Module (checker.py)

Verifies every factual statement in Agent 1's answer against the exact same
three retrieved policy chunks. Returns a structured verification report
indicating PASS or FAIL, supported/unsupported statements, citation issues,
and actionable feedback for revision.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import List, Optional

from groq import APIError, AuthenticationError, Groq, RateLimitError

from src.answerer import format_retrieved_context
from src.retriever import RetrievedChunk

CHECKER_SYSTEM_PROMPT = """SYSTEM ROLE:
You are a strict HR Policy Verification Agent (Checker).
Your job is to examine every factual statement in the Answerer's response and verify whether it is 100% supported by the provided retrieved policy chunks.

VERIFICATION RULES:
1. Do NOT approve an answer merely because it sounds reasonable or matches general HR knowledge.
2. Every factual claim (numbers, eligibility, durations, rules, procedures) MUST be explicitly present in the retrieved chunks.
3. Check that page numbers and section citations match the retrieved chunks accurately. Note: if a chunk's text itself contains a section heading (e.g., "5. Casual Leave (CL)"), citing either that heading from the chunk text OR the chunk's section metadata is valid.
4. If the Answerer states that the document does not contain sufficient information to answer the question, and the retrieved chunks indeed do not answer the question, return PASS.
5. If any claim is unsupported, fabricated, assumed, or has missing/incorrect citations, return FAIL with clear feedback.

OUTPUT FORMAT:
Return ONLY valid JSON with these exact keys:
{
  "verification_status": "PASS" or "FAIL",
  "supported_statements": ["..."],
  "unsupported_statements": ["..."],
  "missing_or_incorrect_citations": ["..."],
  "feedback": "Clear instructions for the Answerer if FAIL, or brief confirmation if PASS.",
  "revision_required": true or false
}"""


@dataclass
class VerificationResult:
    """Structured output from Agent 2 (Checker)."""

    verification_status: str
    supported_statements: List[str]
    unsupported_statements: List[str]
    missing_or_incorrect_citations: List[str]
    feedback: str
    revision_required: bool


def _extract_json_dict(raw_text: str) -> dict:
    """Parse JSON from the LLM response, handling optional markdown code blocks."""
    cleaned = raw_text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Checker returned malformed JSON: {exc}"
                ) from exc
        raise RuntimeError("Checker response did not contain valid JSON.")


class CheckerAgent:
    """Agent 2: Audits Agent 1's answer against the retrieved evidence."""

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

    def verify_answer(
        self,
        question: str,
        answer: str,
        chunks: List[RetrievedChunk],
    ) -> VerificationResult:
        """
        Verify every factual statement and citation in `answer` against `chunks`.
        """
        context_text = format_retrieved_context(chunks)
        user_prompt = (
            f"USER QUESTION:\n{question}\n\n"
            f"RETRIEVED POLICY CHUNKS:\n{context_text}\n\n"
            f"AGENT 1 ANSWER TO VERIFY:\n{answer}\n\n"
            "Verify every statement and citation strictly against the retrieved chunks "
            "and return the JSON verification report."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": CHECKER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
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
            raise RuntimeError(f"Groq API error while verifying answer: {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"Unexpected error calling Groq API: {exc}") from exc

        if not response or not response.choices:
            raise RuntimeError("Unexpected empty response from Groq API (Checker).")

        raw_content = response.choices[0].message.content
        if not raw_content or not raw_content.strip():
            raise RuntimeError("Groq API returned blank verification text (Checker).")

        data = _extract_json_dict(raw_content)

        status = str(data.get("verification_status", "FAIL")).upper()
        if status not in {"PASS", "FAIL"}:
            status = "FAIL"

        supported = [str(s) for s in data.get("supported_statements", [])]
        unsupported = [str(s) for s in data.get("unsupported_statements", [])]
        citations = [str(c) for c in data.get("missing_or_incorrect_citations", [])]
        feedback = str(data.get("feedback", "")).strip() or (
            "All statements verified." if status == "PASS" else "Please revise unsupported claims."
        )
        revision_required = bool(data.get("revision_required", status == "FAIL"))

        # Enforce consistency: if unsupported statements or bad citations exist, status must be FAIL
        if unsupported or citations:
            status = "FAIL"
            revision_required = True

        return VerificationResult(
            verification_status=status,
            supported_statements=supported,
            unsupported_statements=unsupported,
            missing_or_incorrect_citations=citations,
            feedback=feedback,
            revision_required=revision_required,
        )
