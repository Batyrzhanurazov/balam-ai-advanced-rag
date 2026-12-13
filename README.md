# Help Center RAG Assistant — Public Foundation "Balam-ai"

**Demo video (Module 3 — Base RAG):** https://youtu.be/h0AfDv07geg  
**Demo video (Module 4 — Advanced RAG):** https://youtu.be/cPMLEfMYUf8

A Retrieval-Augmented Generation (RAG) conversational assistant built for the real **Public Foundation "Balam-ai"** (`Общественный фонд «Балам-ай»`, [balam-ai.kz](https://balam-ai.kz/)) — a charitable organization operating 6 rehabilitation centers for children and adults with disabilities in Astana, Kazakhstan.

See [PROJECT.md](PROJECT.md) for detailed architecture, dataset design, requirements, and limitations.

---

## Tech Stack

- **Runtime:** Python 3.12
- **LLM & Embeddings (`google-genai`):**
  - Chat generation: `gemini-3.5-flash-lite`
  - Dense embeddings: `gemini-embedding-001` (3072 dimensions)
- **Vector Database:** `qdrant-client` (local persistent mode in `qdrant_db/`, `COSINE` similarity, zero Docker overhead)
- **Web UI:** `streamlit` (interactive chat with category filter, similarity threshold controls, multi-turn history, and expandable retrieved source cards)
- **Dataset & Config:** `pyyaml` (YAML front matter), `python-dotenv`

---

## Project Structure

```text
3_rag/
├── data/
│   └── raw/                    # 13 real annotated Russian Markdown docs from balam-ai.kz
├── src/
│   ├── __init__.py
│   ├── embeddings_client.py    # Gemini Embeddings wrapper (batching + retry)
│   ├── llm_client.py           # Gemini Chat wrapper with system instructions
│   ├── vector_store.py         # Local Qdrant vector store + deterministic UUIDv5 + category filter
│   ├── ingest.py               # YAML/Markdown parser, ## section chunker, Qdrant indexer
│   ├── rag.py                  # RAGPipeline (retrieval, min_score=0.58 fallback, XML grounding)
│   └── app.py                  # Streamlit chat UI
├── eval/
│   └── evaluate.py             # End-to-end RAG evaluation (Hit Rate, MRR, Citation & Fallback checks)
├── tests/
│   └── test_unit.py            # Fast offline unit tests (chunker, local Qdrant, RAG logic)
├── .env.example                # Environment variable template
├── PROJECT.md                  # Full EPAM project specification
├── README.md                   # Quickstart & usage guide
└── requirements.txt            # Python dependencies
```

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and set your Google Gemini API key:

```bash
cp .env.example .env
```

```ini
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

### 3. Index Knowledge Base into Local Qdrant

Parse all 13 Markdown documents in `data/raw/`, split them into semantic chunks, generate `gemini-embedding-001` vectors, and upsert them into `qdrant_db/`:

```bash
.venv/bin/python -m src.ingest
```

*(Note: if the Streamlit app is already running, stop it with `Ctrl+C` before running `src.ingest --recreate` so the local Qdrant storage lock is free for writing.)*

### 4. Launch the Streamlit Chat UI

```bash
.venv/bin/streamlit run src/app.py
```

### 5. Run Evaluation & Unit Tests

Run the 10-question RAG evaluation benchmark (8 in-domain retrieval/citation checks + 2 out-of-domain pre-LLM fallback checks; works even while Streamlit is running via an automatic read-only Qdrant snapshot):

```bash
.venv/bin/python -m eval.evaluate
```

Run fast offline unit tests (no API key or network required):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## Evaluation Results (`eval/evaluate.py`)

Verified on 56 indexed chunks (`top_k = 4`, `min_score = 0.58`):

| Metric | Score |
| :--- | ---: |
| **Retrieval Hit Rate @ 4** (10 RU/KK/EN in-domain queries) | **100.0% (10/10)** |
| **Mean Reciprocal Rank (MRR)** | **1.000** |
| **Answer Citation Rate** (`[1]`, `[2]` inline references) | **100.0% (10/10)** |
| **Out-of-Domain Pre-LLM Fallback Accuracy** | **100.0% (2/2)** |
| **Overall Pass Rate** | **100.0% (12/12)** |

---

## Advanced RAG Experiments (`ADVANCED_RAG_REPORT.md`)

Using **24 anonymized real-world WhatsApp inquiries** (`eval/whatsapp_benchmark.json`) and 100% local **Ollama** inference (`bge-m3` + `qwen2.5:7b`), we iteratively enhanced the system from a naive dense baseline to a production-ready **Hybrid Search (Dense + BM25 RRF) + Colloquial Query Rewriting + 3-Class Intent Triage** pipeline:

| Metric | Baseline (Iter 0) | Final (Iter 3) | Relative Gain |
| :--- | :---: | :---: | :---: |
| **Context Recall@3** (`N=19`) | 68.4% | **89.5%** | **+30.8%** |
| **MRR@3** (`N=19`) | 0.658 | **0.833** | **+26.6%** |
| **Operational Triage Accuracy** (`N=24`) | 41.7% | **95.8%** | **+129.7%** |
| **End-to-End Task Success** (`N=24`) | 33.3% | **91.7%** | **+175.4%** |

Run the automated benchmark locally:

```bash
.venv/bin/python -m eval.advanced_eval --mode baseline
.venv/bin/python -m eval.advanced_eval --mode iter3_calibrated
```

See [ADVANCED_RAG_REPORT.md](ADVANCED_RAG_REPORT.md) for the full kick-off setup, error analysis, and iteration-by-iteration report.

---

## Key Features

- **Real Annotated Dataset:** 13 clean Russian Markdown files (~5,000 words) with YAML metadata (`id`, `title`, `category`, `language`, `source`, `last_updated`) covering enrollment documents, 8 state-standard special social services (ССУ), Tomatis therapy, adaptive school, equipment, safety, 6 Astana branches, 10 social projects, "Sezim" volunteer club, donations, and 46 partners.
- **Multilingual Cross-Lingual RAG (`RU` / `KK` / `EN`):** Automatically detects Kazakh (literary `қазақша` and colloquial Cyrillic such as `калай кире алам`) and English queries, rewrites them into Russian for high-recall Qdrant retrieval, and answers fluently in the user's language while preserving exact citations.
- **Tuned Pre-LLM Similarity Gate (`min_score = 0.58`):** Filters out off-topic queries before calling the generative model while passing relevant domain queries (`score ~0.65–0.87`).
- **Strict Grounding & Safety Guardrails:** Answers strictly from `<chunk>` context with inline `[1]`, `[2]` citations, and refuses medical diagnoses or legal prescriptions by directing users to foundation specialists and Call-center contacts.
- **Idempotent Indexing & Concurrent Read Support:** Deterministic `uuid5(doc_id, chunk_index)` point IDs prevent duplicate vectors on re-runs, and automatic read-only snapshots allow running CLI/evaluation tools alongside an active Streamlit session.
