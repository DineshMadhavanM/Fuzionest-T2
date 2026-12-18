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

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Two-Agent RAG Policy Assistant</title>
  <style>
    :root {
      --sidebar-bg: #17243A;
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
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      overflow: hidden;
    }

    /* Left Sidebar (ChatGPT / Gemini style) */
    .sidebar {
      width: 280px;
      background: var(--sidebar-bg);
      color: #F8FAFC;
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
      border-right: 1px solid #0f172a;
    }
    .sidebar-header {
      padding: 18px 16px 14px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.98rem;
      font-weight: 700;
      color: #FFFFFF;
      margin-bottom: 4px;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--verified);
    }
    .brand-sub {
      font-size: 0.76rem;
      color: #94A3B8;
      margin-bottom: 12px;
    }
    .new-chat-btn {
      width: 100%;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.2);
      background: rgba(255, 255, 255, 0.08);
      color: #FFFFFF;
      font-weight: 600;
      font-size: 0.86rem;
      cursor: pointer;
      text-align: left;
      transition: background 0.15s ease;
    }
    .new-chat-btn:hover { background: rgba(255, 255, 255, 0.16); }

    .history-section {
      flex: 1;
      overflow-y: auto;
      padding: 12px 10px;
    }
    .history-title-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 0 8px 8px;
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94A3B8;
    }
    .clear-btn {
      background: none;
      border: none;
      color: #94A3B8;
      font-size: 0.72rem;
      cursor: pointer;
      padding: 0;
    }
    .clear-btn:hover { color: #FFFFFF; }
    .history-item {
      width: 100%;
      background: transparent;
      border: none;
      color: #E2E8F0;
      text-align: left;
      padding: 9px 10px;
      border-radius: 8px;
      font-size: 0.84rem;
      cursor: pointer;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      margin-bottom: 4px;
      display: block;
    }
    .history-item:hover, .history-item.active {
      background: rgba(255, 255, 255, 0.12);
      color: #FFFFFF;
    }
    .history-empty {
      padding: 8px 10px;
      font-size: 0.82rem;
      color: #64748B;
    }

    /* Main Chat Workspace */
    .main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
      background: var(--bg);
    }
    .chat-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 24px 20px 32px;
    }
    .chat-container {
      max-width: 880px;
      margin: 0 auto;
    }

    /* Welcome screen */
    .welcome {
      text-align: center;
      padding: 40px 12px 20px;
    }
    .welcome h1 {
      margin: 0 0 8px;
      font-size: 1.75rem;
      color: var(--heading);
    }
    .welcome p {
      margin: 0 0 24px;
      color: var(--muted);
      font-size: 0.95rem;
    }
    .demo-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 12px;
      text-align: left;
    }
    .demo-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      cursor: pointer;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .demo-card:hover {
      border-color: var(--heading);
      box-shadow: 0 4px 12px rgba(23, 36, 58, 0.08);
    }
    .demo-tag {
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      color: var(--heading);
      margin-bottom: 4px;
    }
    .demo-text {
      font-size: 0.86rem;
      color: var(--text);
    }

    /* Chat messages */
    .msg-row {
      margin-bottom: 22px;
    }
    .user-bubble-wrap {
      display: flex;
      justify-content: flex-end;
      margin-bottom: 14px;
    }
    .user-bubble {
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--heading);
      padding: 12px 16px;
      border-radius: 14px 14px 4px 14px;
      max-width: 78%;
      font-weight: 500;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .assistant-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .assistant-card.pass { border-left: 4px solid var(--verified); }
    .assistant-card.fail { border-left: 4px solid var(--warning); }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 10px;
    }
    .card-title {
      font-size: 0.95rem;
      font-weight: 700;
      color: var(--heading);
    }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
    }
    .badge.pass { background: var(--verified); color: #FFFFFF; }
    .badge.fail { background: var(--warning); color: #FFFFFF; }
    .badge.warn { background: #FEF3C7; color: var(--warning); border: 1px solid #FDE68A; }
    .badge.info { background: #E2E8F0; color: var(--heading); }
    .answer-body {
      font-size: 0.95rem;
      color: var(--text);
      white-space: pre-wrap;
      line-height: 1.6;
    }
    .sources-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
    }
    .source-chip {
      font-size: 0.76rem;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--heading);
      padding: 4px 10px;
      border-radius: 6px;
      font-weight: 500;
    }

    details.audit-drawer {
      margin-top: 12px;
      border-top: 1px solid var(--border);
      padding-top: 10px;
    }
    details.audit-drawer summary {
      cursor: pointer;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--heading);
      user-select: none;
    }
    .audit-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 12px;
    }
    @media (max-width: 780px) {
      .sidebar { display: none; }
      .audit-grid { grid-template-columns: 1fr; }
    }
    .agent-box {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      margin-bottom: 8px;
      font-size: 0.85rem;
    }
    .agent-box.answerer { background: var(--answerer-bg); border-left: 4px solid #2563EB; }
    .agent-box.checker-pass { background: var(--checker-bg); border-left: 4px solid var(--verified); }
    .agent-box.checker-fail { background: #FFFBEB; border-left: 4px solid var(--warning); }
    .agent-title {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-weight: 700;
      color: var(--heading);
      margin-bottom: 4px;
    }
    .chunk {
      background: var(--card);
      border: 1px solid var(--border);
      border-left: 3px solid var(--heading);
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 8px;
      font-size: 0.83rem;
      color: var(--text);
    }
    .chunk-meta {
      font-size: 0.75rem;
      font-weight: 700;
      color: var(--heading);
      margin-bottom: 4px;
    }
    .sub-list { margin: 4px 0 0; padding-left: 18px; }

    /* Bottom Composer (ChatGPT / Gemini style) */
    .composer-wrap {
      background: var(--bg);
      border-top: 1px solid var(--border);
      padding: 14px 20px 18px;
    }
    .composer {
      max-width: 880px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
      background: var(--card);
      border: 1px solid #CBD5E1;
      border-radius: 14px;
      padding: 8px 10px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    }
    .composer input {
      flex: 1;
      border: none;
      outline: none;
      background: transparent;
      font-size: 0.96rem;
      color: var(--heading);
      padding: 6px 8px;
    }
    .composer button {
      padding: 10px 18px;
      border-radius: 10px;
      border: none;
      background: var(--sidebar-bg);
      color: #FFFFFF;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.9rem;
    }
    .composer button:disabled { opacity: 0.55; cursor: not-allowed; }
    .loading-row {
      display: flex;
      align-items: center;
      gap: 10px;
      color: var(--heading);
      font-weight: 600;
      font-size: 0.92rem;
    }
    .spinner {
      width: 16px;
      height: 16px;
      border: 2.5px solid #CBD5E1;
      border-top-color: var(--sidebar-bg);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="sidebar-header">
      <div class="brand"><span class="dot"></span> Policy Assistant</div>
      <div class="brand-sub">Two-Agent RAG &middot; Fuzionest Task 2</div>
      <button class="new-chat-btn" onclick="startNewChat()">+ New Chat</button>
    </div>
    <div class="history-section">
      <div class="history-title-row">
        <span>Recent History</span>
        <button class="clear-btn" onclick="clearHistory()">Clear</button>
      </div>
      <div id="historyList"></div>
    </div>
  </aside>

  <main class="main">
    <div class="chat-scroll" id="chatScroll">
      <div class="chat-container" id="chatFeed"></div>
    </div>

    <div class="composer-wrap">
      <div class="composer">
        <input id="questionInput" type="text" placeholder="Message Two-Agent Policy Assistant..." />
        <button id="askBtn" onclick="askQuestion()">Send</button>
      </div>
    </div>
  </main>

  <script>
    const STORAGE_KEY = 'fuzionest_rag_chats_v1';
    let chats = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
    let activeChatId = chats.length ? chats[0].id : null;

    function saveChats() {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(chats.slice(0, 25)));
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

    function startNewChat() {
      activeChatId = null;
      renderSidebar();
      renderChatFeed();
      document.getElementById('questionInput').focus();
    }

    function selectChat(id) {
      activeChatId = id;
      renderSidebar();
      renderChatFeed();
    }

    function clearHistory() {
      chats = [];
      activeChatId = null;
      saveChats();
      renderSidebar();
      renderChatFeed();
    }

    function renderSidebar() {
      const list = document.getElementById('historyList');
      if (!chats.length) {
        list.innerHTML = '<div class="history-empty">No recent questions yet.</div>';
        return;
      }
      list.innerHTML = chats.map(c => `
        <button class="history-item ${c.id === activeChatId ? 'active' : ''}" onclick="selectChat('${c.id}')" title="${escapeHtml(c.title)}">
          ${escapeHtml(c.title)}
        </button>
      `).join('');
    }

    function renderTurnHtml(msg) {
      if (msg.loading) {
        return `
          <div class="msg-row">
            <div class="user-bubble-wrap"><div class="user-bubble">${escapeHtml(msg.question)}</div></div>
            <div class="assistant-card"><div class="loading-row"><span class="spinner"></span>Retrieving top 3 chunks and verifying with Agent 1 &amp; Agent 2...</div></div>
          </div>
        `;
      }
      if (msg.error) {
        return `
          <div class="msg-row">
            <div class="user-bubble-wrap"><div class="user-bubble">${escapeHtml(msg.question)}</div></div>
            <div class="assistant-card fail"><div class="answer-body" style="color:#DC2626">${escapeHtml(msg.error)}</div></div>
          </div>
        `;
      }

      const d = msg.data;
      const revisions = Math.max(0, d.history.length - 1);
      const cardCls = d.verified ? 'pass' : 'fail';
      const statusBadge = d.verified
        ? '<span class="badge pass">VERIFIED &middot; PASS</span>'
        : '<span class="badge fail">UNVERIFIED &middot; FAIL</span>';
      const revBadge = `<span class="badge ${revisions > 0 ? 'warn' : 'info'}">${revisions} Revision(s)</span>`;

      const sourceRefs = d.sources.length
        ? d.sources.map(s => `Page ${s.page_number} (${escapeHtml(s.section_name)})`).join(' · ')
        : 'No matching policy pages';
      const notFoundMsg = 'does not contain sufficient information';

      let agentLogs = '';
      for (const turn of d.history) {
        const label = turn.round === 0 ? 'Agent 1 &ndash; Initial Draft' : `Agent 1 &ndash; Revision ${turn.round}`;
        const isNotMentioned = turn.answer.toLowerCase().includes(notFoundMsg);
        const a1Status = isNotMentioned ? 'Not mentioned in document' : 'Answered with policy citations';
        agentLogs += `
          <div class="agent-box answerer">
            <div class="agent-title"><span>${label}</span><span class="badge info">Answerer</span></div>
            <div><strong>Status:</strong> ${a1Status}<br/><strong>Citations:</strong> ${sourceRefs}</div>
          </div>
        `;

        const isPass = turn.verification.verification_status === 'PASS';
        const chkClass = isPass ? 'checker-pass' : 'checker-fail';
        const chkBadge = isPass ? '<span class="badge pass">PASS</span>' : '<span class="badge fail">FAIL</span>';
        const chkSummary = isPass
          ? (isNotMentioned ? 'Verified: Not mentioned in document' : `Verified citations (${sourceRefs})`)
          : 'Verification failed — revision requested';

        agentLogs += `
          <div class="agent-box ${chkClass}">
            <div class="agent-title"><span>Agent 2 &ndash; Checker</span>${chkBadge}</div>
            <div><strong>Result:</strong> ${chkSummary}<br/><strong>Feedback:</strong> ${escapeHtml(turn.verification.feedback)}</div>
        `;
        if (turn.verification.unsupported_statements.length) {
          agentLogs += '<div><strong>Unsupported:</strong><ul class="sub-list">' +
            turn.verification.unsupported_statements.map(s => `<li>${escapeHtml(s)}</li>`).join('') +
            '</ul></div>';
        }
        if (turn.verification.missing_or_incorrect_citations.length) {
          agentLogs += '<div><strong>Citation Issues:</strong><ul class="sub-list">' +
            turn.verification.missing_or_incorrect_citations.map(s => `<li>${escapeHtml(s)}</li>`).join('') +
            '</ul></div>';
        }
        agentLogs += '</div>';
      }

      const chunksHtml = d.retrieved_chunks.map(c => `
        <div class="chunk">
          <div class="chunk-meta">Chunk ${c.index} &middot; Page ${c.page_number} &middot; ${escapeHtml(c.section_name)}</div>
          <div>${escapeHtml(c.text)}</div>
        </div>
      `).join('');

      const sourcesHtml = d.sources.length
        ? '<div class="sources-row">' + d.sources.map(s => `<span class="source-chip">Page ${s.page_number} &middot; ${escapeHtml(s.section_name)}</span>`).join('') + '</div>'
        : '';

      return `
        <div class="msg-row">
          <div class="user-bubble-wrap"><div class="user-bubble">${escapeHtml(msg.question)}</div></div>
          <div class="assistant-card ${cardCls}">
            <div class="card-header">
              <span class="card-title">Policy Assistant</span>
              <div>${revBadge} ${statusBadge}</div>
            </div>
            <div class="answer-body">${formatAnswerHtml(d.final_answer)}</div>
            ${sourcesHtml}
            <details class="audit-drawer" open>
              <summary>Agent 1 &amp; Agent 2 Verification + Retrieved Top-3 Chunks</summary>
              <div class="audit-grid">
                <div>${agentLogs}</div>
                <div>${chunksHtml}</div>
              </div>
            </details>
          </div>
        </div>
      `;
    }

    function renderChatFeed() {
      const feed = document.getElementById('chatFeed');
      const chat = chats.find(c => c.id === activeChatId);
      if (!chat || !chat.messages.length) {
        feed.innerHTML = `
          <div class="welcome">
            <h1>Two-Agent RAG Policy Assistant</h1>
            <p>Ask any question about the HR Leave Policy. Answers are verified by Agent 2 against the top 3 retrieved chunks.</p>
            <div class="demo-grid">
              <div class="demo-card" onclick="useSample(this)" data-q="Can unused leave be carried forward to a subsequent contract, and how are holidays sandwiched between leave treated?">
                <div class="demo-tag">Q1 &middot; Policy Rules</div>
                <div class="demo-text">Can unused leave be carried forward to a subsequent contract, and how are holidays sandwiched between leave treated?</div>
              </div>
              <div class="demo-card" onclick="useSample(this)" data-q="How many days of Casual Leave and Earned Leave are contractual employees entitled to?">
                <div class="demo-tag">Q2 &middot; Leave Entitlement</div>
                <div class="demo-text">How many days of Casual Leave and Earned Leave are contractual employees entitled to?</div>
              </div>
              <div class="demo-card" onclick="useSample(this)" data-q="Does the policy provide a monthly gym membership or internet reimbursement?">
                <div class="demo-tag">Q3 &middot; Unanswerable</div>
                <div class="demo-text">Does the policy provide a monthly gym membership or internet reimbursement?</div>
              </div>
            </div>
          </div>
        `;
        return;
      }
      feed.innerHTML = chat.messages.map(renderTurnHtml).join('');
      const scroll = document.getElementById('chatScroll');
      scroll.scrollTop = scroll.scrollHeight;
    }

    function useSample(el) {
      document.getElementById('questionInput').value = el.getAttribute('data-q');
      askQuestion();
    }

    async function askQuestion() {
      const input = document.getElementById('questionInput');
      const btn = document.getElementById('askBtn');
      const question = input.value.trim();
      if (!question) return;

      input.value = '';
      btn.disabled = true;

      let chat = chats.find(c => c.id === activeChatId);
      if (!chat) {
        chat = { id: 'chat_' + Date.now(), title: question, messages: [] };
        chats.unshift(chat);
        activeChatId = chat.id;
      }

      const pendingMsg = { question, loading: true };
      chat.messages.push(pendingMsg);
      saveChats();
      renderSidebar();
      renderChatFeed();

      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question })
        });
        const data = await res.json();
        pendingMsg.loading = false;
        if (!res.ok) {
          pendingMsg.error = data.error || 'Request failed';
        } else {
          pendingMsg.data = data;
        }
      } catch (err) {
        pendingMsg.loading = false;
        pendingMsg.error = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
        saveChats();
        renderChatFeed();
      }
    }

    document.getElementById('questionInput').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') askQuestion();
    });

    renderSidebar();
    renderChatFeed();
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
