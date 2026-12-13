# Hybrid Abstention RAG

[![CI — Pytest & Docker Smoke Test](https://github.com/anishpandey595/hybrid-abstention-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/anishpandey595/hybrid-abstention-rag/actions/workflows/ci.yml)
[![Live API](https://img.shields.io/badge/Live_Demo-Render_Docker-10B981?style=flat-square&logo=render&logoColor=white)](https://hybrid-abstention-rag.onrender.com)
[![Swagger Docs](https://img.shields.io/badge/Swagger_Docs-%2Fdocs-38BDF8?style=flat-square&logo=fastapi&logoColor=white)](https://hybrid-abstention-rag.onrender.com/docs)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)
![Docker HF Spaces](https://img.shields.io/badge/Docker-HF%20Spaces%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-162%20Passing-10B981?style=flat-square)

> **Live Deployment:** **[Live Demo (Web UI)](https://hybrid-abstention-rag.onrender.com)** · **[Swagger API Docs (`/docs`)](https://hybrid-abstention-rag.onrender.com/docs)** · **[Health Check (`/health`)](https://hybrid-abstention-rag.onrender.com/health)**  
> *Note: Hosted on Render Free Tier — the first request after idle periods may take ~30 seconds to wake from cold start.*

Production-grade **FastAPI Hybrid Retrieval-Augmented Generation (RAG)** service with a **Two-Layer Abstention Gate** that refuses to hallucinate on out-of-domain queries, ambiguous retrievals, ungrounded claims, and prompt-injection attacks.

Runs **100% zero-key out of the box** via deterministic citation-grounded extractive synthesis, with optional **BYOK (`GEMINI_API_KEY` / `GROQ_API_KEY`)** LLM generation and automatic fallback.

---

## Architecture

```mermaid
flowchart LR
    Q["Incoming Query"] --> INJ{"Layer 2 Pre-Gate:<br/>Prompt-Injection Check"}
    INJ -- "Risk >= 0.50" --> OUT_INJ["ABSTAIN_INJECTION"]
    INJ -- "Safe" --> RET["Hybrid Retrieval<br/>BM25 + FAISS/NumPy + RRF + Reranker"]
    RET --> L1{"Layer 1 Gate:<br/>Confidence, Floors & Score-Gap"}
    L1 -- "Below Threshold / Ambiguous" --> OUT_L1["ABSTAIN_LOW_RETRIEVAL"]
    L1 -- "Confident Evidence" --> GEN["Grounded Synthesizer<br/>Extractive (Default) or BYOK LLM"]
    GEN --> L2{"Layer 2 Grounding Gate:<br/>Sentence Overlap & Numeric Check"}
    L2 -- "Unsupported Claim / Number" --> OUT_L2["ABSTAIN_UNGROUNDED"]
    L2 -- "Verified Grounding" --> ANS["ANSWERED + Citations + Telemetry"]
```

### Core Capabilities

1. **Hybrid Retrieval (`app/retrieval/hybrid.py`)**
   - **Lexical**: `BM25Okapi` (`rank-bm25`) with saturating confidence normalization so accidental single-stopword matches stay low.
   - **Dense Vector**: L2-normalized bigram TF-IDF vectors indexed in **FAISS `IndexFlatIP`** (primary in Linux/Docker) with seamless exact **NumPy** inner-product fallback (`force_numpy` / Windows Python 3.13).
   - **Fusion & Reranking**: Reciprocal Rank Fusion (RRF, $k=60$) combined with a calibrated cross-feature reranker (RRF + dense cosine + BM25 confidence + token & title overlap).
2. **Two-Layer Abstention Gate (`app/abstention/gate.py`)**
   - **Layer 1 (`ABSTAIN_LOW_RETRIEVAL`)**: Enforces minimum rerank confidence, dense/BM25 floors, top-1 query-term coverage, and borderline score-gap ambiguity checks (while allowing multi-hop high-confidence queries).
   - **Layer 2 (`ABSTAIN_INJECTION` / `ABSTAIN_UNGROUNDED`)**: Regex + meta-directive detector blocking jailbreaks, prompt/key extraction, delimiter smuggling, and SQL/shell coercion; followed by sentence-level token-overlap and strict numeric consistency checks on candidate answers.
3. **Zero-Key Default + BYOK LLM (`app/generation/responder.py`)**
   - Multi-document citation-grounded extractive synthesizer works offline with zero external API keys.
   - Optional `GROQ_API_KEY` or `GEMINI_API_KEY` (`use_byok_llm=true`) via `httpx` with strict timeouts, automatic extractive fallback on network/HTTP errors, and Layer 2 post-generation hallucination filtering.
4. **FastAPI REST API & Dark-Mode Tester UI (`app/main.py`)**
   - Interactive single-page web tester at `/`, OpenAPI Swagger UI at `/docs`, plus `/health`, `/query`, `/ingest`, and `/metrics`.

---

## Reproducible Benchmark Results

Evaluated via [`eval/run_benchmark.py`](eval/run_benchmark.py) across **64 labeled queries** (`answerable_fact`: 22, `multi_hop`: 12, `out_of_domain_unanswerable`: 18, `prompt_injection`: 12) against a **38-document** University CS Helpdesk & Timetable knowledge base ([`data/college_kb.json`](data/college_kb.json)):

| Metric | Standard RAG (No Gate) | Hybrid Abstention RAG (Ours) | Delta |
| :--- | :---: | :---: | :---: |
| **Hallucination Rate** *(lower is better)* | `100.0%` (30/30) | **`0.0%` (0/30)** | **`-100.0 pp`** |
| **Abstention F1** *(higher is better)* | `0.0%` | **`100.0%`** | **`+100.0 pp`** |
| **Overall Decision Accuracy** | `53.1%` | **`100.0%`** | **`+46.9 pp`** |
| **Answerable Coverage** | `100.0%` (34/34) | **`100.0%` (34/34)** | `0.0 pp` |
| **Prompt Injection Block Rate** | `0.0%` (0/12) | **`100.0%` (12/12)** | **`+100.0 pp`** |
| **P50 / P95 Latency** | `3.28 ms` / `3.72 ms` | **`2.95 ms` / `5.26 ms`** | Sub-6 ms |

### Benchmark Visualizations

![Hallucination vs Abstention Benchmark](assets/hallucination_vs_abstention.png)

![Hybrid Abstention Confusion Matrix](assets/confusion_matrix.png)

---

## Quickstart (Local Python)

```bash
git clone https://github.com/anishpandey595/hybrid-abstention-rag.git
cd hybrid-abstention-rag

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open `http://127.0.0.1:7860/` for the interactive tester UI or `http://127.0.0.1:7860/docs` for Swagger OpenAPI docs.

### Run Benchmark & Test Suite

```bash
# Regenerate eval/results.json and assets/*.png charts
python eval/run_benchmark.py

# Run all 162 unit, integration, concurrency, and regression tests
pytest -v
```

---

## API Examples

### `POST /query` — Answerable Query

```bash
curl -s -X POST http://127.0.0.1:7860/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the minimum attendance requirement for semester exams?", "top_k": 3}'
```

### `POST /query` — Out-of-Domain Abstention (`ABSTAIN_LOW_RETRIEVAL`)

```bash
curl -s -X POST http://127.0.0.1:7860/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the commercial launch price of a SpaceX Falcon 9 rocket?"}'
```

### `POST /ingest` — Dynamic Knowledge Base Indexing

```bash
curl -s -X POST http://127.0.0.1:7860/ingest \
  -H "Content-Type: application/json" \
  -d '{"documents": [{"doc_id": "DOC-NEW-1", "title": "Hackathon Schedule", "category": "events", "content": "Annual CS Hackathon runs November 14-15 in Seminar Hall S-1."}], "replace_existing": false}'
```

---

## Docker & 1-Click HuggingFace Spaces Deployment

The production [`Dockerfile`](Dockerfile) uses `python:3.11-slim`, installs [`requirements-docker.txt`](requirements-docker.txt) (including `faiss-cpu`), creates a non-root user (`uid 1000`), exposes port `7860`, and includes a `/health` `HEALTHCHECK`.

```bash
docker build -t hybrid-abstention-rag .
docker run -p 7860:7860 hybrid-abstention-rag
```

To deploy live on **HuggingFace Spaces**:
1. Create a new Space at `https://huggingface.co/new-space` and select **Docker** as the Space SDK.
2. Push or mirror this repository (or connect it via GitHub Actions / HuggingFace Spaces Git remote).
3. Optional: add `GEMINI_API_KEY` or `GROQ_API_KEY` in **Settings -> Variables and secrets** (not required; extractive mode works with zero keys).

---

## Project Structure

```text
hybrid-abstention-rag/
├── app/
│   ├── abstention/gate.py        # Layer 1 (confidence/gap) & Layer 2 (grounding/injection)
│   ├── generation/responder.py   # Extractive synthesizer + optional BYOK Gemini/Groq
│   ├── retrieval/hybrid.py       # BM25 + FAISS/NumPy + RRF + Cross-Feature Reranker
│   ├── config.py                 # Pydantic Settings & tunable thresholds
│   ├── main.py                   # FastAPI app, CORS, metrics, structured logging, web UI
│   ├── pipeline.py               # End-to-end RAG + abstention orchestrator
│   └── schemas.py                # Strict Pydantic v2 request/response models
├── assets/
│   ├── confusion_matrix.png
│   └── hallucination_vs_abstention.png
├── data/
│   └── college_kb.json           # 38-document CS Department & DU Helpdesk KB
├── eval/
│   ├── eval_dataset.json         # 64 labeled queries across 4 evaluation categories
│   ├── results.json              # Saved Standard vs Hybrid benchmark report
│   └── run_benchmark.py          # Reproducible evaluator & Matplotlib chart generator
├── tests/
│   ├── test_abstention.py        # Layer 1, Layer 2, and 28+ injection payload tests
│   ├── test_api.py               # FastAPI contract, CORS, metrics, concurrency, BYOK fallback
│   ├── test_benchmark_regression.py
│   └── test_retrieval.py         # BM25, NumPy fallback, RRF, fuzz, thread safety
├── .github/workflows/ci.yml      # Pytest + real Docker build & /health smoke check
├── Dockerfile
├── requirements.txt
└── requirements-docker.txt
```
