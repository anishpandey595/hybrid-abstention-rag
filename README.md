# Hybrid Abstention RAG

A FastAPI Retrieval-Augmented Generation (RAG) service combining BM25, FAISS / NumPy dense search, Reciprocal Rank Fusion (RRF), and a two-layer abstention gate designed to cite sources when documents answer the question and refuse cleanly when they do not.

<table>
  <tr>
    <td width="50%"><img src="./assets/hybrid-rag-01-grounded-query.png" width="100%" alt="Grounded citation query" /></td>
    <td width="50%"><img src="./assets/hybrid-rag-03-abstention-gate.png" width="100%" alt="Abstention gate refusing unsupported query" /></td>
  </tr>
</table>

## What It Actually Solves

- **Hybrid retrieval without fragile defaults** — `BM25Okapi` lexical matching paired with L2-normalized bigram vectors in FAISS (`IndexFlatIP`) with automatic NumPy fallback on environments without FAISS.
- **Two-layer abstention gate** — Layer 1 checks rerank confidence, term coverage, and score gaps (`ABSTAIN_LOW_RETRIEVAL`). Layer 2 blocks prompt-injection attempts (`ABSTAIN_INJECTION`) and unsupported numeric or factual claims (`ABSTAIN_UNGROUNDED`).
- **Runs zero-key out of the box** — Default extractive synthesis requires no external API key; optional BYOK `GROQ_API_KEY` / `GEMINI_API_KEY` generation falls back automatically on errors.

## Benchmark Summary (`n = 64` Labeled Queries)

| Metric | Standard RAG (No Gate) | Hybrid Abstention RAG | Delta |
| :--- | :---: | :---: | :---: |
| **Hallucination Rate** | `100.0%` (30/30) | **`0.0%` (0/30)** | `-100.0 pp` |
| **Abstention F1** | `0.0%` | **`100.0%`** | `+100.0 pp` |
| **Overall Decision Accuracy** | `53.1%` | **`100.0%`** | `+46.9 pp` |
| **Prompt Injection Block Rate** | `0.0%` (0/12) | **`100.0%` (12/12)** | `+100.0 pp` |
| **P50 / P95 Latency** | `3.28 ms` / `3.72 ms` | **`2.95 ms` / `5.26 ms`** | Sub-6 ms |

<table>
  <tr>
    <td width="50%"><img src="./assets/hallucination_vs_abstention.png" width="100%" alt="Hallucination vs abstention benchmark chart" /></td>
    <td width="50%"><img src="./assets/confusion_matrix.png" width="100%" alt="Confusion matrix" /></td>
  </tr>
</table>

## Quickstart (Local Python)

```bash
git clone https://github.com/anishpandey595/hybrid-abstention-rag.git
cd hybrid-abstention-rag

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open `http://127.0.0.1:7860/` for the interactive tester UI or `/docs` for OpenAPI docs.

```bash
# Run benchmark & regenerate charts
python eval/run_benchmark.py

# Run test suite (162 tests)
pytest -v
```

> Hosted demo (Render free tier — may wake from cold start): [hybrid-abstention-rag.onrender.com](https://hybrid-abstention-rag.onrender.com).

---

<p align="center">
  <sub>Part of <a href="https://github.com/anishpandey595">Anish Kumar Pandey's</a> workshop · Also see:
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
