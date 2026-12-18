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
      --bg: #0b1120;
      --bg-soft: #111827;
      --card: #162033;
      --card-2: #1c2840;
      --border: #28354f;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --pass: #22c55e;
      --pass-bg: rgba(34, 197, 94, 0.14);
      --fail: #f87171;
      --fail-bg: rgba(248, 113, 113, 0.14);
      --warn: #fbbf24;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 45%);
      color: var(--text);
      line-height: 1.55;
      min-height: 100vh;
    }
    .container {
      max-width: 1080px;
      margin: 0 auto;
      padding: 28px 20px 60px;
    }
    .hero {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 20px;
    }
    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.28);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--pass);
      box-shadow: 0 0 8px var(--pass);
    }
    h1 {
      margin: 0 0 6px;
      font-size: 1.85rem;
      font-weight: 700;
      color: #fff;
      letter-spacing: -0.02em;
    }
    .subtitle {
      color: var(--muted);
      font-size: 0.95rem;
      margin: 0;
    }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px;
      margin-bottom: 20px;
    }
    .meta-pill {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
    }
    .meta-label {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 2px;
    }
    .meta-value {
      font-size: 0.9rem;
      font-weight: 600;
      color: #f8fafc;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .search-panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      margin-bottom: 20px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .input-box {
      display: flex;
      gap: 10px;
      margin-bottom: 12px;
    }
    input[type="text"] {
      flex: 1;
      padding: 13px 16px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg-soft);
      color: #fff;
      font-size: 0.98rem;
      outline: none;
      transition: border-color 0.15s ease;
    }
    input[type="text"]:focus {
      border-color: var(--accent);
    }
    button.primary {
      padding: 13px 22px;
      border-radius: 10px;
      border: none;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #08101e;
      font-weight: 700;
      cursor: pointer;
      font-size: 0.95rem;
      transition: transform 0.1s ease, opacity 0.15s ease;
    }
    button.primary:hover { opacity: 0.94; }
    button.primary:active { transform: scale(0.98); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .samples-label {
      font-size: 0.78rem;
      color: var(--muted);
      margin-bottom: 8px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .samples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .sample-btn {
      background: var(--bg-soft);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.83rem;
      font-weight: 500;
      cursor: pointer;
      text-align: left;
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    .sample-btn:hover {
      border-color: var(--accent);
      background: var(--card-2);
    }
    .sample-tag {
      color: var(--accent);
      font-weight: 700;
      margin-right: 6px;
    }
    .stepper {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 20px;
    }
    .step {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 0.82rem;
      color: var(--muted);
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .step.active {
      border-color: var(--accent);
      color: #fff;
      background: rgba(56, 189, 248, 0.1);
    }
    .step.done {
      border-color: rgba(34, 197, 94, 0.45);
      color: #dcfce7;
      background: rgba(34, 197, 94, 0.08);
    }
    .step-num {
      width: 22px;
      height: 22px;
      border-radius: 50%;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 0.75rem;
      background: var(--bg-soft);
      border: 1px solid var(--border);
      flex-shrink: 0;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 840px) {
      .grid-2 { grid-template-columns: 1fr; }
      .stepper { grid-template-columns: 1fr 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 16px;
    }
    .card.final-pass {
      border-color: rgba(34, 197, 94, 0.5);
      background: linear-gradient(180deg, rgba(34, 197, 94, 0.08), var(--card));
    }
    .card.final-fail {
      border-color: rgba(248, 113, 113, 0.5);
      background: linear-gradient(180deg, rgba(248, 113, 113, 0.08), var(--card));
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }
    .card h2 {
      margin: 0;
      font-size: 1rem;
      font-weight: 700;
      color: #f8fafc;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.03em;
    }
    .badge.pass { background: var(--pass-bg); color: var(--pass); border: 1px solid rgba(34, 197, 94, 0.35); }
    .badge.fail { background: var(--fail-bg); color: var(--fail); border: 1px solid rgba(248, 113, 113, 0.35); }
    .badge.info { background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.3); }
    .answer-body {
      font-size: 0.96rem;
      color: #f1f5f9;
      white-space: pre-wrap;
    }
    .sources-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
    }
    .source-chip {
      font-size: 0.78rem;
      background: var(--bg-soft);
      border: 1px solid var(--border);
      color: var(--accent);
      padding: 4px 10px;
      border-radius: 6px;
    }
    .timeline-item {
      border-left: 2px solid var(--border);
      padding-left: 14px;
      margin-left: 6px;
      margin-bottom: 14px;
    }
    .agent-box {
      background: var(--bg-soft);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 10px;
    }
    .agent-box.checker-pass { border-left: 3px solid var(--pass); }
    .agent-box.checker-fail { border-left: 3px solid var(--fail); }
    .agent-box.answerer { border-left: 3px solid var(--accent); }
    .agent-title {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.84rem;
      font-weight: 700;
      margin-bottom: 6px;
      color: #fff;
    }
    .chunk {
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent-2);
      padding: 10px 12px;
      margin-bottom: 10px;
      background: var(--bg-soft);
      border-radius: 8px;
      font-size: 0.85rem;
      color: #cbd5e1;
    }
    .chunk-meta {
      font-size: 0.76rem;
      font-weight: 700;
      color: var(--accent);
      margin-bottom: 4px;
    }
    .sub-list {
      margin: 6px 0 0;
      padding-left: 18px;
      font-size: 0.86rem;
      color: #cbd5e1;
    }
    .loading-card {
      display: flex;
      align-items: center;
      gap: 12px;
      color: var(--accent);
      font-weight: 600;
    }
    .spinner {
      width: 18px;
      height: 18px;
      border: 2.5px solid rgba(56, 189, 248, 0.25);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .error { color: var(--fail); font-weight: 600; }
  </style>
</head>
<body>
  <div class="container">
    <div class="hero">
      <div>
        <div class="eyebrow"><span class="dot"></span> Fuzionest Internship &middot; Task 2</div>
        <h1>Two-Agent RAG Policy Assistant</h1>
        <p class="subtitle">ChromaDB Semantic Retrieval + Answerer &amp; Checker Verification Loop (Max 2 Revisions)</p>
      </div>
    </div>

    <div class="meta-grid" id="statusBar">
      <div class="meta-pill"><div class="meta-label">Policy Document</div><div class="meta-value">Loading...</div></div>
      <div class="meta-pill"><div class="meta-label">Pages / Chunks</div><div class="meta-value">...</div></div>
      <div class="meta-pill"><div class="meta-label">Embeddings</div><div class="meta-value">all-MiniLM-L6-v2</div></div>
      <div class="meta-pill"><div class="meta-label">Groq LLM</div><div class="meta-value">...</div></div>
    </div>

    <div class="search-panel">
      <div class="input-box">
        <input id="questionInput" type="text" placeholder="Ask a question about the HR leave policy..." />
        <button id="askBtn" class="primary" onclick="askQuestion()">Ask Policy Assistant</button>
      </div>
      <div class="samples-label">Demo Questions (Click to Run)</div>
      <div class="samples">
        <button class="sample-btn" data-q="Can unused leave be carried forward to a subsequent contract, and how are holidays sandwiched between leave treated?" onclick="useSample(this)">
          <span class="sample-tag">Q1</span>Carry-forward &amp; sandwich holiday rules
        </button>
        <button class="sample-btn" data-q="How many days of Casual Leave and Earned Leave are contractual employees entitled to?" onclick="useSample(this)">
          <span class="sample-tag">Q2</span>Casual Leave &amp; Earned Leave entitlement
        </button>
        <button class="sample-btn" data-q="Does the policy provide a monthly gym membership or internet reimbursement?" onclick="useSample(this)">
          <span class="sample-tag">Q3</span>Unanswerable: Gym membership or internet reimbursement
        </button>
      </div>
    </div>

    <div class="stepper" id="stepper">
      <div class="step" id="step1"><span class="step-num">1</span>Retrieve Top-3 Chunks</div>
      <div class="step" id="step2"><span class="step-num">2</span>Agent 1: Answerer</div>
      <div class="step" id="step3"><span class="step-num">3</span>Agent 2: Checker</div>
      <div class="step" id="step4"><span class="step-num">4</span>Verified Output</div>
    </div>

    <div id="results"></div>
  </div>

  <script>
    async function loadStatus() {
      const res = await fetch('/status');
      const data = await res.json();
      document.getElementById('statusBar').innerHTML = `
        <div class="meta-pill"><div class="meta-label">Policy Document</div><div class="meta-value" title="${escapeHtml(data.document_name)}">${escapeHtml(data.document_name)}</div></div>
        <div class="meta-pill"><div class="meta-label">Indexed Content</div><div class="meta-value">${data.total_pages} Pages &middot; ${data.total_chunks} Chunks</div></div>
        <div class="meta-pill"><div class="meta-label">Embeddings + Vector DB</div><div class="meta-value">all-MiniLM-L6-v2 &middot; ChromaDB</div></div>
        <div class="meta-pill"><div class="meta-label">Groq LLM</div><div class="meta-value">${escapeHtml(data.model_name)}</div></div>
      `;
    }

    function useSample(btn) {
      document.getElementById('questionInput').value = btn.getAttribute('data-q');
      askQuestion();
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    function formatAnswerHtml(str) {
      let safe = escapeHtml(str);
      safe = safe.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
      return safe;
    }

    function setStepper(mode, revisions) {
      const ids = ['step1', 'step2', 'step3', 'step4'];
      ids.forEach(id => {
        const el = document.getElementById(id);
        el.className = 'step';
      });
      if (mode === 'running') {
        document.getElementById('step1').classList.add('active');
        document.getElementById('step2').classList.add('active');
        document.getElementById('step3').classList.add('active');
      } else if (mode === 'done') {
        ids.forEach(id => document.getElementById(id).classList.add('done'));
        document.getElementById('step3').innerHTML = `<span class="step-num">3</span>Agent 2: Checker (${revisions} rev)`;
      }
    }

    async function askQuestion() {
      const input = document.getElementById('questionInput');
      const btn = document.getElementById('askBtn');
      const results = document.getElementById('results');
      const question = input.value.trim();
      if (!question) return;

      btn.disabled = true;
      btn.textContent = 'Running Agents...';
      setStepper('running', 0);
      results.innerHTML = '<div class="card loading-card"><span class="spinner"></span>Retrieving top 3 chunks from ChromaDB and running Answerer &amp; Checker agents...</div>';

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

        const revisions = Math.max(0, data.history.length - 1);
        setStepper('done', revisions);

        const finalClass = data.verified ? 'final-pass' : 'final-fail';
        const finalBadge = data.verified
          ? '<span class="badge pass">VERIFIED &middot; PASS</span>'
          : '<span class="badge fail">UNVERIFIED &middot; FAIL</span>';

        let html = `
          <div class="card ${finalClass}">
            <div class="card-header">
              <h2>Final Answer</h2>
              <div>
                <span class="badge info">${revisions} Revision(s)</span>
                ${finalBadge}
              </div>
            </div>
            <div class="answer-body">${formatAnswerHtml(data.final_answer)}</div>
        `;

        if (data.sources.length) {
          html += '<div class="sources-row">' +
            data.sources.map(s => `<span class="source-chip">Page ${s.page_number} &middot; ${escapeHtml(s.section_name)}</span>`).join('') +
            '</div>';
        }
        html += '</div>';

        html += '<div class="grid-2">';

        // Left column: Two-Agent Conversation Timeline
        html += '<div class="card"><div class="card-header"><h2>Two-Agent Verification Log</h2></div><div class="timeline-item">';
        for (const turn of data.history) {
          const label = turn.round === 0
            ? 'Agent 1 &ndash; Initial Answer'
            : `Agent 1 &ndash; Revised Answer (Round ${turn.round})`;

          html += `
            <div class="agent-box answerer">
              <div class="agent-title"><span>${label}</span><span class="badge info">Answerer</span></div>
              <div class="answer-body">${formatAnswerHtml(turn.answer)}</div>
            </div>
          `;

          const isPass = turn.verification.verification_status === 'PASS';
          const chkClass = isPass ? 'checker-pass' : 'checker-fail';
          const chkBadge = isPass ? '<span class="badge pass">PASS</span>' : '<span class="badge fail">FAIL</span>';

          html += `
            <div class="agent-box ${chkClass}">
              <div class="agent-title"><span>Agent 2 &ndash; Checker Audit</span>${chkBadge}</div>
              <div class="answer-body"><strong>Feedback:</strong> ${escapeHtml(turn.verification.feedback)}</div>
          `;
          if (turn.verification.unsupported_statements.length) {
            html += '<div style="margin-top:6px"><strong>Unsupported Claims:</strong><ul class="sub-list">' +
              turn.verification.unsupported_statements.map(s => `<li>${escapeHtml(s)}</li>`).join('') +
              '</ul></div>';
          }
          if (turn.verification.missing_or_incorrect_citations.length) {
            html += '<div style="margin-top:6px"><strong>Citation Issues:</strong><ul class="sub-list">' +
              turn.verification.missing_or_incorrect_citations.map(s => `<li>${escapeHtml(s)}</li>`).join('') +
              '</ul></div>';
          }
          html += '</div>';
        }
        html += '</div></div>';

        // Right column: Retrieved Top-3 Chunks
        html += '<div class="card"><div class="card-header"><h2>Retrieved Top-3 Context</h2><span class="badge info">ChromaDB</span></div>';
        for (const c of data.retrieved_chunks) {
          html += `
            <div class="chunk">
              <div class="chunk-meta">Chunk ${c.index} &middot; Page ${c.page_number} &middot; ${escapeHtml(c.section_name)}</div>
              <div>${escapeHtml(c.text)}</div>
            </div>
          `;
        }
        html += '</div>';

        html += '</div>';
        results.innerHTML = html;
      } catch (err) {
        results.innerHTML = `<div class="card error">Error: ${escapeHtml(err.message)}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = 'Ask Policy Assistant';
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
