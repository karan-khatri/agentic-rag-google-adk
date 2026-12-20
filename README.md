# Agentic RAG with Google ADK

A document question-answering agent built with **Google's Agent Development Kit (ADK)**.
It answers questions about official University of Florence (UNIFI) student documents,
in English or Italian, and cites the document and page for every fact.

Unlike a plain RAG pipeline that searches once and answers with whatever it finds,
the agent **decides** what to do: it searches the knowledge base, rewrites its query
and searches again when the results don't answer the question, and falls back to the
web only when the documents don't cover the topic.

## How it works

```mermaid
flowchart LR
    A[PDFs in data/raw] --> B[parse_pymupdf.py<br/>text, bboxes, fonts,<br/>footer removal]
    B --> C[data/parsed/*.jsonl]
    C --> D[ingest.py<br/>bge-m3 embeddings]
    D --> E[(ChromaDB)]
    U[User question] --> F[ADK agent]
    F -- search_documents --> E
    F -- list_documents --> E
    F -- web_search fallback --> W[DuckDuckGo]
    F --> R[Answer with citations<br/>document, p. N]
```

**Agent loop.** The agent is an LLM in a loop with three tools:

| Tool | Purpose |
|---|---|
| `search_documents(query, source?)` | Semantic search over the indexed pages; can be narrowed to one document |
| `list_documents()` | Lets the agent see which documents it knows about |
| `web_search(query)` | Fallback when the documents have nothing relevant |

Its policy, defined in the instruction: search first → if the passages don't answer the
question, retry once with different keywords → only then search the web, and say so
explicitly. Every fact is cited as *(document name, p. N)*.

## Retrieval evaluation

`eval_retrieval.py` checks whether the page containing the answer is retrieved, using
20 questions written against the documents (Italian and English, including paraphrases,
exact identifiers and boundary cases), plus questions that no document answers.

| Metric | Result |
|---|---|
| hit@3 | 19 / 20 |
| hit@5 (what the agent receives) | 20 / 20 |
| MRR | 0.82 |

> Measured locally with `bge-m3` on a corpus that also included a private report, which
> is not part of this repository. A fresh clone will score lower on the report questions
> until you add your own documents and update the test set.

### Design decisions backed by the evals

- **Distance measures topic, not whether the answer is present.** An on-topic question
  with no answer in the documents scored the *lowest* distance of all questions (0.599).
  So relevance is decided in two layers: a distance threshold in code filters out
  off-topic questions (correct hits ≤ 1.23, off-topic ≥ 1.40), and the LLM judges
  whether on-topic passages actually contain the answer.
- **Header/footer removal.** Text that repeats on more than half the pages (after
  stripping trailing page numbers) is removed before embedding, so a shared footer
  doesn't make every page look alike.
- **Multilingual embeddings.** `bge-m3` handles English questions over Italian
  documents; `nomic-embed-text` is supported as an alternative (with its required
  query/document prefixes).

### Known limitations

- **Page-level chunks.** A page covering several topics gets a diluted embedding
  (e.g. "How do you fix the SQL injection?" retrieves the right page only at rank 4).
  Next step: section-level chunking.
- **Exhaustive questions** ("how many…", "does it ever mention…") can't be answered
  reliably from top-k retrieval.
- **Images are not parsed.** Text inside screenshots or scanned pages is ignored.
  Next step: Docling with OCR.

## Project structure

```
book_tutor/
  agent.py          ADK agent and its tools
  rag.py            embeddings, ChromaDB access, search
parse_pymupdf.py    PDF -> JSONL (text blocks with bounding boxes and font sizes)
ingest.py           JSONL -> ChromaDB
eval_retrieval.py   retrieval evaluation (hit@k, MRR, threshold calibration)
test_search.py      quick manual search check
data/raw/           source PDFs (only public documents are committed)
```

## Setup

**Requirements:** Python 3.11+, [Ollama](https://ollama.com), and an API key for an
OpenAI-compatible LLM endpoint (or a Gemini key).

### 1. Create and activate a virtual environment

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Pull the embedding model

```bash
ollama pull bge-m3
```
Ollama must be running while you ingest documents and use the agent.

### 4. Configure your API key

Copy `.env.example` to `book_tutor/.env` and fill in your values:
```bash
cp .env.example book_tutor/.env          # Windows: copy .env.example book_tutor\.env
```
`book_tutor/.env` is git-ignored. Never commit it.

### 5. Index the documents

Put your PDFs in `data/raw/`, then run:
```bash
python parse_pymupdf.py     # PDF -> data/parsed/*.jsonl
python ingest.py            # JSONL -> chroma_db/
python eval_retrieval.py    # optional: measure retrieval quality
```
If you change the embedding model, delete `chroma_db/` and run `ingest.py` again.

### 6. Run the agent

```bash
adk web
```
Open the URL it prints, select `book_tutor`, and ask a question, e.g.
*"Quanto è la borsa mensile con ISEE sotto 30.000 euro?"* or
*"What happens if I come back early from my exchange?"*

If the `adk` command isn't found on Windows, use:
```powershell
python -m google.adk.cli web
```

## Tech stack

Google ADK · LiteLLM · ChromaDB · Ollama (bge-m3) · PyMuPDF · DuckDuckGo search · Python
