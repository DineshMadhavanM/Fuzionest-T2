"""
Two-Agent RAG Policy Assistant – Web UI Server (server.py)

Lightweight HTTP server using Python's built-in `http.server` (no extra
dependencies required) that exposes the Two-Agent RAG pipeline at
http://127.0.0.1:8000.
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

from dotenv import load_dotenv

from main import MAX_REVISION_ROUNDS, resolve_pdf_path
from src.answerer import INSUFFICIENT_INFO_MESSAGE, AnswererAgent
from src.checker import CheckerAgent
from src.embeddings import EmbeddingModel
from src.ingestion import load_and_chunk_pdf
from src.retriever import PolicyRetriever

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Two-Agent RAG Policy Assistant</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pass: #22c55e;
      --fail: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 920px;
      margin: 0 auto;
      padding: 24px 16px 48px;
    }
    h1 { margin: 0 0 6px; font-size: 1.6rem; color: #fff; }
    .subtitle { color: var(--muted); margin-bottom: 18px; font-size: 0.95rem; }
    .status-bar {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      margin-bottom: 18px;
      font-size: 0.9rem;
      color: var(--muted);
    }
    .status-bar strong { color: var(--text); }
    .input-box {
      display: flex;
      gap: 10px;
      margin-bottom: 12px;
    }
    input[type="text"] {
      flex: 1;
      padding: 12px 14px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: #fff;
      font-size: 1rem;
    }
    button {
      padding: 12px 20px;
      border-radius: 8px;
      border: none;
      background: var(--accent);
      color: #0f172a;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.95rem;
    }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .samples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 22px;
    }
    .sample-btn {
      background: var(--card);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 10px;
      font-size: 0.82rem;
      font-weight: 500;
    }
    .sample-btn:hover { border-color: var(--accent); }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 16px;
    }
    .card h2 {
      margin: 0 0 10px;
      font-size: 1.05rem;
      color: var(--accent);
    }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      margin-left: 8px;
    }
    .badge.pass { background: rgba(34, 197, 94, 0.18); color: var(--pass); }
    .badge.fail { background: rgba(239, 68, 68, 0.18); color: var(--fail); }
    .chunk {
      border-left: 3px solid var(--accent);
      padding: 6px 10px;
      margin-bottom: 8px;
      background: rgba(15, 23, 42, 0.5);
      border-radius: 0 6px 6px 0;
      font-size: 0.9rem;
    }
    pre, .pre-wrap {
      white-space: pre-wrap;
      font-family: inherit;
      margin: 0;
    }
    ul { margin: 6px 0 0; padding-left: 20px; }
    .error { color: var(--fail); font-weight: 600; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Two-Agent RAG Policy Assistant</h1>
    <div class="subtitle">Fuzionest Internship Task 2 &middot; Answerer + Checker Verification Loop</div>

    <div class="status-bar" id="statusBar">Loading policy status...</div>

    <div class="input-box">
      <input id="questionInput" type="text" placeholder="Ask a question about the HR leave policy..." />
      <button id="askBtn" onclick="askQuestion()">Ask</button>
    </div>

    <div class="samples">
      <button class="sample-btn" onclick="useSample(this.textContent)">Can unused leave be carried forward to a subsequent contract, and how are holidays sandwiched between leave treated?</button>
      <button class="sample-btn" onclick="useSample(this.textContent)">How many days of Casual Leave and Earned Leave are contractual employees entitled to?</button>
      <button class="sample-btn" onclick="useSample(this.textContent)">Does the policy provide a monthly gym membership or internet reimbursement?</button>
    </div>

    <div id="results"></div>
  </div>

  <script>
    async function loadStatus() {
      const res = await fetch('/status');
      const data = await res.json();
      document.getElementById('statusBar').innerHTML =
        `<strong>Document:</strong> ${data.document_name} &nbsp;|&nbsp; ` +
        `<strong>Pages:</strong> ${data.total_pages} &nbsp;|&nbsp; ` +
        `<strong>Chunks:</strong> ${data.total_chunks} &nbsp;|&nbsp; ` +
        `<strong>Model:</strong> ${data.model_name}`;
    }

    function useSample(text) {
      document.getElementById('questionInput').value = text;
      askQuestion();
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    async function askQuestion() {
      const input = document.getElementById('questionInput');
      const btn = document.getElementById('askBtn');
      const results = document.getElementById('results');
      const question = input.value.trim();
      if (!question) return;

      btn.disabled = true;
      btn.textContent = 'Thinking...';
      results.innerHTML = '<div class="card">Retrieving top 3 chunks and running Answerer & Checker agents...</div>';

      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question })
        });
        const data = await res.json();
        if (!res.ok) {
          results.innerHTML = `<div class="card error">${escapeHtml(data.error || 'Request failed')}</div>`;
          return;
        }

        let html = '';

        html += '<div class="card"><h2>Retrieved Top-3 Context</h2>';
        for (const c of data.retrieved_chunks) {
          html += `<div class="chunk"><strong>Chunk ${c.index} &ndash; Page ${c.page_number}</strong> (Section: ${escapeHtml(c.section_name)})<br/>${escapeHtml(c.text)}</div>`;
        }
        html += '</div>';

        for (const turn of data.history) {
          const label = turn.round === 0 ? 'Agent 1 &ndash; Initial Answer' : `Agent 1 &ndash; Revised Answer (Round ${turn.round})`;
          html += `<div class="card"><h2>${label}</h2><div class="pre-wrap">${escapeHtml(turn.answer)}</div></div>`;

          const badgeClass = turn.verification.verification_status === 'PASS' ? 'pass' : 'fail';
          html += `<div class="card"><h2>Agent 2 &ndash; Checker <span class="badge ${badgeClass}">${turn.verification.verification_status}</span></h2>`;
          html += `<div class="pre-wrap"><strong>Feedback:</strong> ${escapeHtml(turn.verification.feedback)}</div>`;
          if (turn.verification.unsupported_statements.length) {
            html += '<div><strong>Unsupported Claims:</strong><ul>' +
              turn.verification.unsupported_statements.map(s => `<li>${escapeHtml(s)}</li>`).join('') +
              '</ul></div>';
          }
          if (turn.verification.missing_or_incorrect_citations.length) {
            html += '<div><strong>Citation Issues:</strong><ul>' +
              turn.verification.missing_or_incorrect_citations.map(s => `<li>${escapeHtml(s)}</li>`).join('') +
              '</ul></div>';
          }
          html += '</div>';
        }

        const finalBadge = data.verified ? '<span class="badge pass">VERIFIED</span>' : '<span class="badge fail">UNVERIFIED</span>';
        html += `<div class="card"><h2>Final Answer ${finalBadge}</h2><div class="pre-wrap">${escapeHtml(data.final_answer)}</div>`;
        if (data.sources.length) {
          html += '<div style="margin-top:12px"><strong>Sources:</strong><ul>' +
            data.sources.map(s => `<li>${escapeHtml(s.document_name)}, Page ${s.page_number} (Section: ${escapeHtml(s.section_name)})</li>`).join('') +
            '</ul></div>';
        }
        html += '</div>';

        results.innerHTML = html;
      } catch (err) {
        results.innerHTML = `<div class="card error">Error: ${escapeHtml(err.message)}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = 'Ask';
      }
    }

    document.getElementById('questionInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') askQuestion();
    });

    loadStatus();
  </script>
</body>
</html>
"""


class AppState:
    """Holds initialized RAG components for HTTP requests."""

    def __init__(self) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        load_dotenv(os.path.join(base_dir, ".env"))

        pdf_path = resolve_pdf_path(base_dir)
        chroma_dir = os.path.join(base_dir, "chroma_db")

        chunks, summary = load_and_chunk_pdf(pdf_path, chunk_size=500, overlap=100)
        self.summary = summary

        embedding_model = EmbeddingModel()
        self.retriever = PolicyRetriever(
            embedding_model=embedding_model,
            persist_directory=chroma_dir,
        )
        self.retriever.index_chunks(chunks)

        self.answerer = AnswererAgent()
        self.checker = CheckerAgent()


def run_two_agent_pipeline(state: AppState, question: str) -> Dict[str, Any]:
    """Execute retrieval + Answerer/Checker loop and return structured JSON."""
    chunks = state.retriever.retrieve(question, top_k=3)
    retrieved_payload = [
        {
            "index": idx,
            "page_number": c.page_number,
            "section_name": c.section_name,
            "document_name": c.document_name,
            "text": c.text,
        }
        for idx, c in enumerate(chunks, start=1)
    ]

    if not chunks:
        return {
            "retrieved_chunks": [],
            "history": [],
            "final_answer": INSUFFICIENT_INFO_MESSAGE,
            "verified": False,
            "sources": [],
        }

    history: List[Dict[str, Any]] = []
    current_answer = state.answerer.generate_answer(question=question, chunks=chunks)
    verification = state.checker.verify_answer(
        question=question,
        answer=current_answer,
        chunks=chunks,
    )
    history.append(
        {
            "round": 0,
            "answer": current_answer,
            "verification": {
                "verification_status": verification.verification_status,
                "supported_statements": verification.supported_statements,
                "unsupported_statements": verification.unsupported_statements,
                "missing_or_incorrect_citations": verification.missing_or_incorrect_citations,
                "feedback": verification.feedback,
            },
        }
    )

    revision_round = 0
    while (
        verification.verification_status == "FAIL"
        and revision_round < MAX_REVISION_ROUNDS
    ):
        revision_round += 1
        current_answer = state.answerer.generate_answer(
            question=question,
            chunks=chunks,
            previous_answer=current_answer,
            checker_feedback=verification.feedback,
        )
        verification = state.checker.verify_answer(
            question=question,
            answer=current_answer,
            chunks=chunks,
        )
        history.append(
            {
                "round": revision_round,
                "answer": current_answer,
                "verification": {
                    "verification_status": verification.verification_status,
                    "supported_statements": verification.supported_statements,
                    "unsupported_statements": verification.unsupported_statements,
                    "missing_or_incorrect_citations": verification.missing_or_incorrect_citations,
                    "feedback": verification.feedback,
                },
            }
        )

    seen = set()
    sources = []
    for c in chunks:
        key = (c.document_name, c.page_number, c.section_name)
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "document_name": c.document_name,
                    "page_number": c.page_number,
                    "section_name": c.section_name,
                }
            )

    return {
        "retrieved_chunks": retrieved_payload,
        "history": history,
        "final_answer": current_answer,
        "verified": verification.verification_status == "PASS",
        "sources": sources,
    }


def make_handler(state: AppState):
    class PolicyHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/status":
                self._send_json(
                    200,
                    {
                        "document_name": state.summary["document_name"],
                        "total_pages": state.summary["total_pages"],
                        "total_chunks": state.summary["total_chunks"],
                        "model_name": state.answerer.model_name,
                    },
                )
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/ask":
                self._send_json(404, {"error": "Not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                data = json.loads(raw_body.decode("utf-8"))
                question = str(data.get("question", "")).strip()
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            if not question:
                self._send_json(400, {"error": "Question cannot be empty"})
                return

            try:
                result = run_two_agent_pipeline(state, question)
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return PolicyHandler


def main() -> None:
    print("Initializing Two-Agent RAG Policy Assistant server...")
    state = AppState()
    server = ThreadingHTTPServer((HOST, PORT), make_handler(state))
    print(f"Server running at http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
