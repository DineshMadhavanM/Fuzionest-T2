# Two-Agent RAG Policy Assistant

**Fuzionest Private Limited – Internship Task 2**

A complete, evidence-grounded Python Retrieval-Augmented Generation (RAG) system that answers HR leave policy questions using a PDF document and verifies every factual claim through a two-agent architecture (**Answerer** + **Checker**).

---

## 1. Project Overview

The **Two-Agent RAG Policy Assistant** reads an HR or employee leave policy PDF, splits it into overlapping chunks with page and section metadata, generates local vector embeddings with `sentence-transformers/all-MiniLM-L6-v2`, and stores them persistently in **ChromaDB**. For every user question, the system retrieves the top 3 most relevant chunks and runs a structured two-agent verification loop powered by the **Groq API**:
- **Agent 1 (Answerer)** drafts an answer strictly from the retrieved chunks with page/section citations.
- **Agent 2 (Checker)** audits every factual statement and citation against the exact same 3 chunks.
- If unsupported claims or missing citations are detected, the Checker returns structured feedback and Agent 1 revises its answer (up to **2 revision rounds**).

---

## 2. Problem Statement

Standard single-LLM RAG chatbots can still hallucinate details, assume missing HR rules, or omit citations—especially when answering policy questions where accuracy is critical. By separating **answer generation** (Agent 1) from **strict factual verification** (Agent 2) over the exact same retrieved evidence, this system minimizes hallucinations and transparently flags unverified or unanswerable questions.

---

## 3. System Architecture

```mermaid
flowchart TD
    PDF["HR Leave Policy PDF (data/)"] --> ING["ingestion.py<br/>PyMuPDF Page Extraction & Chunking"]
    ING --> EMB["embeddings.py<br/>all-MiniLM-L6-v2 Vectors"]
    EMB --> DB[("ChromaDB<br/>Persistent Store (chroma_db/)")]

    USER["User Question (CLI)"] --> QEMB["Query Embedding<br/>all-MiniLM-L6-v2"]
    QEMB --> RET["retriever.py<br/>Top-3 Semantic Search"]
    DB --> RET

    RET -->|"Top 3 Chunks + Metadata"| A1["Agent 1: Answerer (Groq API)<br/>Drafts Answer + Citations"]
    RET -->|"Same Top 3 Chunks"| A2["Agent 2: Checker (Groq API)<br/>Verifies Every Statement"]
    A1 -->|"Generated Answer"| A2

    A2 -->|"PASS"| FINAL["Final Verified Answer + Sources"]
    A2 -->|"FAIL (Round <= 2)"| FB["Checker Feedback"]
    FB -->|"Revise Answer"| A1
    A2 -->|"FAIL (After 2 Rounds)"| UNVER["Final Output + Remaining Unsupported Claims"]
```

---

## 4. Technology Stack

| Component | Technology |
| :--- | :--- |
| Programming Language | Python 3.10+ |
| PDF Extraction | PyMuPDF (`pymupdf`) + optional `pytesseract`/`Pillow` OCR fallback |
| Embeddings | Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB (`chromadb.PersistentClient`) |
| LLM Provider & SDK | Groq API (`groq` Python SDK) |
| Environment Config | `python-dotenv` |

No LangChain, LlamaIndex, OpenAI APIs, or paid embedding APIs are used.

---

## 5. How Core RAG Components Work

### Chunking (`src/ingestion.py`)
PDFs are extracted page-by-page using PyMuPDF so every chunk retains its exact **1-indexed page number**, **document name**, **chunk ID**, and detected **section name**. Each page's text is divided into chunks of ~500 characters with a 100-character overlap aligned to word boundaries so policy rules spanning chunk boundaries are not lost.

### Embeddings (`src/embeddings.py`)
Embeddings are dense numerical vector representations of text in semantic space. Texts with similar meanings map to nearby vectors even when exact keywords differ (e.g., *"sick days"* vs. *"medical leave"*). Both document chunks and user questions are embedded using the **same local model** (`sentence-transformers/all-MiniLM-L6-v2`).

### ChromaDB (`src/retriever.py`)
ChromaDB stores chunk text, embeddings, and metadata (`document_name`, `page_number`, `section_name`) locally inside `chroma_db/`. On startup, `index_chunks()` checks existing IDs so restarting the application does not insert duplicate records.

### Semantic Retrieval (`src/retriever.py`)
When a user asks a question, the query is converted into a vector embedding and compared against ChromaDB using cosine similarity. Exactly the **top 3 most relevant chunks** (when available) are returned and shared identically with both agents.

---

## 6. Two-Agent Verification & Revision Workflow

### Agent 1 – Answerer (`src/answerer.py`)
- Uses a structured system prompt instructing it to answer **exclusively** from the retrieved chunks, include page/section citations, and never use outside knowledge.
- Receives Checker feedback during revision rounds to fix unsupported claims or missing citations.

### Agent 2 – Checker (`src/checker.py`)
- Audits every factual statement in Agent 1's response against the same 3 retrieved chunks.
- Returns a structured JSON report containing:
  1. `verification_status`: `PASS` or `FAIL`
  2. `supported_statements`
  3. `unsupported_statements`
  4. `missing_or_incorrect_citations`
  5. `feedback`
  6. `revision_required`

### Revision Loop (`main.py`)
1. User submits a question.
2. Retriever fetches the top 3 chunks from ChromaDB.
3. **Agent 1** generates the initial answer (does **not** count as a revision round).
4. **Agent 2** verifies every statement.
5. If `PASS`, the answer and sources are displayed.
6. If `FAIL`, Checker feedback is printed and sent to Agent 1 for revision, then re-checked by Agent 2.
7. Maximum of **2 revision rounds** are permitted. If still `FAIL` after 2 rounds, remaining unsupported claims are explicitly reported rather than presenting the answer as verified.

---

## 7. Installation & Setup

### 1. Create and Activate a Virtual Environment
```powershell
cd Fuzionest_Two_Agent_RAG
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(Note: If your policy PDF is a scanned image rather than selectable text, install the [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) binary on your OS so `pytesseract` can extract text.)*

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your Groq API key:
```ini
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
POLICY_PDF_PATH=data/Leave-Policy-for-Contractual-Employees.pdf
```
Get a free Groq API key at: https://console.groq.com/keys  
*(Never commit `.env` or expose your API key in logs or README.)*

### 4. Add the HR Leave Policy PDF
Place a 3–5 page **text-based** HR or employee leave policy PDF inside `data/` (for example, `data/leave_policy.pdf` or update `POLICY_PDF_PATH` in `.env`).

**Public Policy PDF Source:**
- Placed in `data/`: `Leave-Policy-for-Contractual-Employees.pdf` — **Indira Gandhi Rashtriya Uran Akademi (IGRUA) Leave Policy for Contractual Employees** (5 pages).
- Example public text-based HR Leave Policy PDFs you can also use:
  - Adobe India Leave and Holiday Policy: https://www.adobe.com/content/dam/cc/en/careers/benefits/pdfs/Adobe-India-Leave-and-Holiday-Policy.pdf
  - IILM University Leave Policy: https://iilm.edu/uploads/all/2023/08/Leave-Policy.pdf

---

## 8. Running the Application

### Option A: Terminal CLI
```powershell
python main.py
```

The CLI will:
1. Extract and chunk the PDF, reporting total pages and chunks.
2. Load `sentence-transformers/all-MiniLM-L6-v2` and index chunks into `chroma_db/`.
3. Prompt you for questions in a continuous loop (type `exit` or `quit` to stop).

### Option B: Web UI Server
```powershell
python server.py
```
Then open **http://127.0.0.1:8000** in your browser to use the interactive Web UI (with Recent History sidebar, Two-Agent Verification Log, and Retrieved Top-3 Context).

---

## 9. Demonstration Questions & Expected Behavior

1. **Question 1 (Explicitly in the policy):**  
   *"Can unused leave be carried forward to a subsequent contract, and how are holidays sandwiched between leave treated?"*  
   **Expected:** Top 3 chunks retrieved (Pages 2 & 5) -> Agent 1 answers with exact rules and citations -> Agent 2 verifies all claims against the chunks and returns `PASS`.

2. **Question 2 (Different section of the policy):**  
   *"How many days of Casual Leave and Earned Leave are contractual employees entitled to?"*  
   **Expected:** Retrieves chunks from Page 3 (`2.5 days` Earned Leave/month, `1 day` Casual Leave/month) -> Agent 1 answers with citations -> Agent 2 returns `PASS`.

3. **Question 3 (Absent from the policy – Unanswerable):**  
   *"Does the company provide a monthly gym membership or internet reimbursement?"*  
   **Expected:** Neither topic exists in the leave policy chunks. Agent 1 responds:  
   `"The provided HR policy document does not contain sufficient information to answer this question."`  
   Agent 2 verifies that Agent 1 did not invent any policy details and returns `PASS`.

---

## 10. Handling Unanswerable Questions

When the retrieved chunks do not contain the requested information, Agent 1 is instructed to respond verbatim:
> *"The provided HR policy document does not contain sufficient information to answer this question."*

Agent 2 confirms that no outside knowledge or assumptions were introduced.

---

## 11. Project Limitations

- **Scanned PDFs:** Scanned image-only PDFs require Tesseract OCR installed on the host OS; text-based PDFs work out of the box.
- **Fixed Top-3 Retrieval:** Answers requiring synthesis across more than 3 dispersed chunks may miss context outside the top 3 matches.
- **Section Detection Heuristics:** Section names are inferred from numbered/uppercase headings and may fall back to `"General"` on unstructured layouts.
- **API Rate Limits:** Dependent on Groq API availability and rate limits for the configured model.
