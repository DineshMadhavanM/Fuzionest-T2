"""
Two-Agent RAG Policy Assistant – Web UI Server (server.py)

Lightweight HTTP server using Python's built-in `http.server` (no extra
dependencies required) that exposes the Two-Agent RAG pipeline at
http://127.0.0.1:8000.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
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

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Two-Agent RAG Policy Assistant</title>
  <style>
    :root {
      --header-bg: #17243A;
      --bg: #F8FAFC;
      --card: #FFFFFF;
      --answerer-bg: #EFF6FF;
      --checker-bg: #F0FDF4;
      --border: #E2E8F0;
      --heading: #17243A;
      --text: #334155;
      --muted: #64748B;
      --verified: #16A34A;
      --warning: #D97706;
      --fail: #DC2626;
      --accent: #17243A;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      min-height: 100vh;
    }
    .app-shell {
      display: grid;
      grid-template-columns: 270px 1fr;
      min-height: 100vh;
    }
    .sidebar {
      background: var(--header-bg);
      color: #E2E8F0;
      padding: 20px 16px;
      border-right: 1px solid #0f172a;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .sidebar-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94A3B8;
      padding-bottom: 8px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    }
    .clear-btn {
      background: transparent;
      border: 1px solid rgba(255, 255, 255, 0.2);
      color: #CBD5E1;
      font-size: 0.72rem;
      padding: 2px 8px;
      border-radius: 6px;
      cursor: pointer;
    }
    .clear-btn:hover { background: rgba(255, 255, 255, 0.1); }
    .history-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      overflow-y: auto;
    }
    .history-empty {
      font-size: 0.82rem;
      color: #94A3B8;
    }
    .history-item {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 8px;
      padding: 9px 10px;
      text-align: left;
      color: #F8FAFC;
      cursor: pointer;
      font-size: 0.82rem;
      transition: background 0.15s ease, border-color 0.15s ease;
    }
    .history-item:hover, .history-item.active {
      background: rgba(255, 255, 255, 0.14);
      border-color: rgba(255, 255, 255, 0.35);
    }
    .history-meta {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 5px;
      font-size: 0.72rem;
      color: #CBD5E1;
    }
    .main-area {
      min-width: 0;
    }
    .top-header {
      background: var(--header-bg);
      color: #FFFFFF;
      padding: 20px 24px;
      border-bottom: 1px solid #0f172a;
    }
    .top-header-inner {
      max-width: 1080px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #E2E8F0;
      background: rgba(255, 255, 255, 0.12);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 8px;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--verified);
    }
    h1 {
      margin: 0 0 4px;
      font-size: 1.65rem;
      font-weight: 700;
      color: #FFFFFF;
      letter-spacing: -0.02em;
    }
    .subtitle {
      color: #CBD5E1;
      font-size: 0.92rem;
      margin: 0;
    }
    .container {
      max-width: 1080px;
      margin: 0 auto;
      padding: 24px 20px 60px;
    }
    .search-panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 18px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .input-box {
      display: flex;
      gap: 10px;
      margin-bottom: 12px;
    }
    input[type="text"] {
      flex: 1;
      padding: 12px 14px;
      border-radius: 8px;
      border: 1px solid #CBD5E1;
      background: #FFFFFF;
      color: var(--heading);
      font-size: 0.98rem;
      outline: none;
      transition: border-color 0.15s ease;
    }
    input[type="text"]:focus {
      border-color: var(--header-bg);
    }
    button.primary {
      padding: 12px 22px;
      border-radius: 8px;
      border: none;
      background: var(--header-bg);
      color: #FFFFFF;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.95rem;
      transition: opacity 0.15s ease;
    }
    button.primary:hover { opacity: 0.92; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .samples-label {
      font-size: 0.75rem;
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
      background: var(--bg);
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
      border-color: var(--header-bg);
      background: #EFF6FF;
    }
    .sample-tag {
      color: var(--header-bg);
      font-weight: 700;
      margin-right: 6px;
    }
    .stepper {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 18px;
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
      border-color: var(--header-bg);
      color: var(--heading);
      background: var(--answerer-bg);
      font-weight: 600;
    }
    .step.done {
      border-color: #BBF7D0;
      color: var(--heading);
      background: var(--checker-bg);
      font-weight: 600;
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
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--heading);
      flex-shrink: 0;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 900px) {
      .app-shell { grid-template-columns: 1fr; }
      .grid-2 { grid-template-columns: 1fr; }
      .stepper { grid-template-columns: 1fr 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .card.final-pass {
      border-left: 4px solid var(--verified);
    }
    .card.final-fail {
      border-left: 4px solid var(--warning);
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
      color: var(--heading);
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
    .badge.pass { background: var(--verified); color: #FFFFFF; }
    .badge.fail { background: var(--warning); color: #FFFFFF; }
    .badge.warn { background: #FEF3C7; color: var(--warning); border: 1px solid #FDE68A; }
    .badge.info { background: #E2E8F0; color: var(--heading); }
    .answer-body {
      font-size: 0.95rem;
      color: var(--text);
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
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--heading);
      padding: 4px 10px;
      border-radius: 6px;
      font-weight: 500;
    }
    .timeline-item {
      border-left: 2px solid var(--border);
      padding-left: 14px;
      margin-left: 6px;
    }
    .agent-box {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 10px;
    }
    .agent-box.answerer {
      background: var(--answerer-bg);
      border-left: 4px solid #2563EB;
    }
    .agent-box.checker-pass {
      background: var(--checker-bg);
      border-left: 4px solid var(--verified);
    }
    .agent-box.checker-fail {
      background: #FFFBEB;
      border-left: 4px solid var(--warning);
    }
    .agent-title {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
      font-weight: 700;
      margin-bottom: 6px;
      color: var(--heading);
    }
    .chunk {
      border: 1px solid var(--border);
      border-left: 3px solid var(--header-bg);
      padding: 10px 12px;
      margin-bottom: 10px;
      background: var(--card);
      border-radius: 8px;
      font-size: 0.85rem;
      color: var(--text);
    }
    .chunk-meta {
      font-size: 0.76rem;
      font-weight: 700;
      color: var(--heading);
      margin-bottom: 4px;
    }
    .sub-list {
      margin: 6px 0 0;
      padding-left: 18px;
      font-size: 0.86rem;
      color: var(--text);
    }
    .loading-card {
      display: flex;
      align-items: center;
      gap: 12px;
      color: var(--heading);
      font-weight: 600;
    }
    .spinner {
      width: 18px;
      height: 18px;
      border: 2.5px solid #CBD5E1;
      border-top-color: var(--header-bg);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .error { color: var(--fail); font-weight: 600; }
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar">
      <div>
        <div class="eyebrow"><span class="dot"></span> Fuzionest Task 2</div>
        <div style="font-weight:700;font-size:1rem;color:#FFFFFF;">Policy Assistant</div>
      </div>
      <div class="sidebar-head">
        <span>Recent History</span>
        <button class="clear-btn" onclick="clearHistory()">Clear</button>
      </div>
      <div class="history-list" id="historyList">
        <div class="history-empty">No questions asked yet.</div>
      </div>
    </aside>

    <div class="main-area">
      <header class="top-header">
        <div class="top-header-inner">
          <div>
            <h1>Two-Agent RAG Policy Assistant</h1>
            <p class="subtitle">ChromaDB Semantic Retrieval + Answerer &amp; Checker Verification Loop (Max 2 Revisions)</p>
          </div>
        </div>
      </header>

  <div class="container">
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
  </div>
  </div>

  <script>
    const HISTORY_KEY = 'fuzionest_rag_history_v1';
    let historyItems = [];
    let activeHistoryId = null;

    function loadHistory() {
      try {
        historyItems = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
      } catch {
        historyItems = [];
      }
      renderHistory();
    }

    function saveHistory(question, data) {
      const item = {
        id: Date.now(),
        question,
        data,
        time: data.timestamp || new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: true })
      };
      historyItems = [item, ...historyItems.filter(h => h.question !== question)].slice(0, 12);
      activeHistoryId = item.id;
      localStorage.setItem(HISTORY_KEY, JSON.stringify(historyItems));
      renderHistory();
    }

    function clearHistory() {
      historyItems = [];
      activeHistoryId = null;
      localStorage.removeItem(HISTORY_KEY);
      renderHistory();
    }

    function selectHistory(id) {
      const item = historyItems.find(h => h.id === id);
      if (!item) return;
      activeHistoryId = id;
      document.getElementById('questionInput').value = item.question;
      renderHistory();
      renderResult(item.data);
    }

    function renderHistory() {
      const list = document.getElementById('historyList');
      if (!historyItems.length) {
        list.innerHTML = '<div class="history-empty">No questions asked yet.</div>';
        return;
      }
      list.innerHTML = historyItems.map(item => {
        const badge = item.data.verified
          ? '<span style="color:#4ADE80;font-weight:700;">PASS</span>'
          : '<span style="color:#FBBF24;font-weight:700;">FAIL</span>';
        const activeClass = item.id === activeHistoryId ? ' active' : '';
        return `
          <button class="history-item${activeClass}" onclick="selectHistory(${item.id})">
            <div>${escapeHtml(item.question)}</div>
            <div class="history-meta"><span>${item.time}</span>${badge}</div>
          </button>
        `;
      }).join('');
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

        saveHistory(question, data);
        renderResult(data);
      } catch (err) {
        results.innerHTML = `<div class="card error">Error: ${escapeHtml(err.message)}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = 'Ask Policy Assistant';
      }
    }

    function renderResult(data) {
      const results = document.getElementById('results');
      const revisions = Math.max(0, data.history.length - 1);
      setStepper('done', revisions);

      const finalClass = data.verified ? 'final-pass' : 'final-fail';
      const finalBadge = data.verified
        ? '<span class="badge pass">VERIFIED &middot; PASS</span>'
        : '<span class="badge fail">UNVERIFIED &middot; FAIL</span>';

      const revBadgeClass = revisions > 0 ? 'warn' : 'info';

      let html = `
        <div class="card ${finalClass}">
          <div class="card-header">
            <h2>Final Answer</h2>
            <div>
              <span class="badge ${revBadgeClass}">${revisions} Revision(s)</span>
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

      html += '<div class="card"><div class="card-header"><h2>Two-Agent Verification Log</h2></div><div class="timeline-item">';
      const notFoundMsg = 'does not contain sufficient information';
      const sourceRefs = data.sources.length
        ? data.sources.map(s => `Page ${s.page_number} (${escapeHtml(s.section_name)})`).join(' · ')
        : 'No matching policy pages';

      for (const turn of data.history) {
        const label = turn.round === 0
          ? 'Agent 1 &ndash; Initial Draft'
          : `Agent 1 &ndash; Revision (Round ${turn.round})`;
        const isNotMentioned = turn.answer.toLowerCase().includes(notFoundMsg);
        const a1Status = isNotMentioned
          ? 'Not mentioned in document'
          : 'Answered with policy citations';

        html += `
          <div class="agent-box answerer">
            <div class="agent-title"><span>${label}</span><span class="badge info">Answerer</span></div>
            <div class="answer-body"><strong>Status:</strong> ${a1Status}<br/><strong>Citations:</strong> ${sourceRefs}</div>
            <details style="margin-top:6px;font-size:0.84rem;">
              <summary style="cursor:pointer;color:var(--heading);font-weight:600;">View full draft</summary>
              <div class="answer-body" style="margin-top:6px;">${formatAnswerHtml(turn.answer)}</div>
            </details>
          </div>
        `;

        const isPass = turn.verification.verification_status === 'PASS';
        const chkClass = isPass ? 'checker-pass' : 'checker-fail';
        const chkBadge = isPass ? '<span class="badge pass">PASS</span>' : '<span class="badge fail">FAIL</span>';
        const chkSummary = isPass
          ? (isNotMentioned ? 'Verified: Not mentioned in document' : `Verified citations (${sourceRefs})`)
          : 'Verification failed — revision requested';

        html += `
          <div class="agent-box ${chkClass}">
            <div class="agent-title"><span>Agent 2 &ndash; Checker Audit</span>${chkBadge}</div>
            <div class="answer-body"><strong>Result:</strong> ${chkSummary}<br/><strong>Feedback:</strong> ${escapeHtml(turn.verification.feedback)}</div>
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
    }

    document.getElementById('questionInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') askQuestion();
    });

    loadHistory();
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
        "timestamp": datetime.now().strftime("%I:%M %p"),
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
