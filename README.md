<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/header-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/header-light.svg" />
  <img alt="Hybrid Abstention RAG" src="./assets/header-light.svg" width="100%" />
</picture>

A FastAPI Retrieval-Augmented Generation engine built around one strict guarantee: **cite real passages when the knowledge base answers the question, and refuse cleanly instead of guessing when it doesn't.** Runs 100% zero-key out of the box.

<table>
  <tr>
    <td width="50%"><img src="./assets/hybrid-rag-01-grounded-query.png" width="100%" alt="Grounded citation query" /></td>
    <td width="50%"><img src="./assets/hybrid-rag-03-abstention-gate.png" width="100%" alt="Abstention gate refusing unsupported query" /></td>
  </tr>
</table>

<details>
  <summary>View multi-chunk specification overview & benchmark charts</summary>
  <br />
  <img src="./assets/hybrid-rag-02-overview.png" width="100%" alt="Multi-chunk overview" />
  <table>
    <tr>
      <td width="50%"><img src="./assets/hallucination_vs_abstention.png" width="100%" alt="Hallucination vs abstention chart" /></td>
      <td width="50%"><img src="./assets/confusion_matrix.png" width="100%" alt="Abstention confusion matrix" /></td>
    </tr>
  </table>
</details>

## Why I Built This

- **Naive RAG guesses when retrieval is weak** — Top-k cosine search always returns *something*, even for completely off-topic questions. Layer 1 checks rerank confidence, term coverage, and score gaps before generating a word.
- **Numbers and prompt injections sneak past basic prompts** — Layer 2 screens for injection directives up front (`ABSTAIN_INJECTION`) and verifies sentence overlap and numeric fidelity on candidate answers (`ABSTAIN_UNGROUNDED`).
- **Zero-key default, optional BYOK LLM** — Extractive citation synthesis works offline without any API key; optionally plug in `GROQ_API_KEY` or `GEMINI_API_KEY` with automatic extractive fallback if an API call fails.

## How It Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/arch-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/arch-light.svg" />
  <img alt="Hybrid Abstention RAG Pipeline" src="./assets/arch-light.svg" width="100%" />
</picture>

## Quickstart

```bash
git clone https://github.com/anishpandey595/hybrid-abstention-rag.git
cd hybrid-abstention-rag

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open `http://127.0.0.1:7860/` for the interactive tester UI, or `/docs` for Swagger OpenAPI docs. Reproduce the evaluation charts anytime with `python eval/run_benchmark.py`.

## Tradeoffs & Current Limits

- **Render free-tier cold starts:** The hosted preview at [hybrid-abstention-rag.onrender.com](https://hybrid-abstention-rag.onrender.com) sleeps when idle and may take ~30 seconds to wake.
- **Dense vectors use lightweight bigram TF-IDF + FAISS/NumPy:** Intentionally avoids heavy neural embedding downloads so it boots fast on low-RAM machines, trading deep paraphrase recall for predictable sub-6 ms latency.

---

<p align="center">
  <sub>Built by <a href="https://github.com/anishpandey595">Anish Kumar Pandey</a> ·
  <a href="https://github.com/anishpandey595/jimmy-website-chatbot">AskJimmy</a> ·
  <a href="https://github.com/anishpandey595/mia-desktop">Mia Desktop</a> ·
  <a href="https://github.com/anishpandey595/hybrid-abstention-rag">Hybrid Abstention RAG</a> ·
  <a href="https://github.com/anishpandey595/expenseflow-slm-finetune">ExpenseFlow SLM</a> ·
  <a href="https://github.com/anishpandey595/career-autopilot-jobscraper">Career Autopilot</a> ·
  <a href="https://github.com/anishpandey595/quick-shot">QuickShot</a></sub>
</p>
