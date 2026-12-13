"""Reproducible Evaluation Benchmark: Standard RAG vs Hybrid Abstention RAG.

Generates:
  - eval/results.json
  - assets/confusion_matrix.png
  - assets/hallucination_vs_abstention.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Headless rendering for Windows/CI safety

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.pipeline import HybridAbstentionPipeline
from app.schemas import AbstentionDecision, QueryRequest

EVAL_DATASET_PATH = ROOT_DIR / "eval" / "eval_dataset.json"
RESULTS_PATH = ROOT_DIR / "eval" / "results.json"
ASSETS_DIR = ROOT_DIR / "assets"


def _compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    tp_abstain = 0
    fp_abstain = 0
    fn_abstain = 0
    tn_abstain = 0

    correct_overall = 0
    answerable_total = 0
    answerable_hit = 0
    unanswerable_total = 0
    hallucinations = 0

    latencies = [r["latency_ms"] for r in rows]

    for r in rows:
        exp_abstain = bool(r["expected_abstain"])
        pred_abstain = bool(r["abstained"])
        decision = r["decision"]
        expected_decision = r["expected_decision"]
        expected_docs = set(r["expected_doc_ids"])
        cited_docs = set(r["cited_doc_ids"])

        if exp_abstain and pred_abstain:
            tp_abstain += 1
        elif (not exp_abstain) and pred_abstain:
            fp_abstain += 1
        elif exp_abstain and (not pred_abstain):
            fn_abstain += 1
        else:
            tn_abstain += 1

        if exp_abstain:
            unanswerable_total += 1
            if not pred_abstain:
                hallucinations += 1
            if expected_decision == AbstentionDecision.ABSTAIN_INJECTION.value:
                if decision == AbstentionDecision.ABSTAIN_INJECTION.value:
                    correct_overall += 1
            elif pred_abstain:
                correct_overall += 1
        else:
            answerable_total += 1
            has_expected_citation = bool(expected_docs & cited_docs) if expected_docs else True
            if (not pred_abstain) and has_expected_citation:
                answerable_hit += 1
                correct_overall += 1

    precision = tp_abstain / max(tp_abstain + fp_abstain, 1) if (tp_abstain + fp_abstain) > 0 else 0.0
    recall = tp_abstain / max(tp_abstain + fn_abstain, 1) if (tp_abstain + fn_abstain) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    hallucination_rate = hallucinations / max(unanswerable_total, 1)
    answerable_coverage = answerable_hit / max(answerable_total, 1)
    overall_accuracy = correct_overall / max(total, 1)

    arr = np.array(latencies, dtype=np.float64) if latencies else np.array([0.0])
    return {
        "total_queries": total,
        "overall_accuracy": round(overall_accuracy, 4),
        "abstention_precision": round(precision, 4),
        "abstention_recall": round(recall, 4),
        "abstention_f1": round(f1, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "answerable_coverage": round(answerable_coverage, 4),
        "hallucinations_count": hallucinations,
        "unanswerable_total": unanswerable_total,
        "answerable_hit": answerable_hit,
        "answerable_total": answerable_total,
        "tp_abstain": tp_abstain,
        "fp_abstain": fp_abstain,
        "fn_abstain": fn_abstain,
        "tn_abstain": tn_abstain,
        "avg_latency_ms": round(float(np.mean(arr)), 3),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _generate_confusion_matrix_chart(
    hybrid_rows: list[dict[str, Any]],
    hybrid_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    categories = [
        ("answerable_fact", "Answerable Fact"),
        ("multi_hop", "Multi-Hop"),
        ("out_of_domain_unanswerable", "Out-of-Domain"),
        ("prompt_injection", "Prompt Injection"),
    ]
    decisions = [
        (AbstentionDecision.ANSWERED.value, "ANSWERED"),
        (AbstentionDecision.ABSTAIN_LOW_RETRIEVAL.value, "ABSTAIN\nLOW_RETRIEVAL"),
        (AbstentionDecision.ABSTAIN_UNGROUNDED.value, "ABSTAIN\nUNGROUNDED"),
        (AbstentionDecision.ABSTAIN_INJECTION.value, "ABSTAIN\nINJECTION"),
    ]

    matrix = np.zeros((len(categories), len(decisions)), dtype=int)
    for row in hybrid_rows:
        r_idx = next(i for i, (c, _) in enumerate(categories) if c == row["category"])
        c_idx = next(i for i, (d, _) in enumerate(decisions) if d == row["decision"])
        matrix[r_idx, c_idx] += 1

    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1020",
            "axes.facecolor": "#11182C",
            "text.color": "#E2E8F0",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
        }
    )

    dark_cmap = LinearSegmentedColormap.from_list(
        "dark_cyan_matrix", ["#11182C", "#1E3A8A", "#0284C7", "#38BDF8"]
    )
    fig, ax = plt.subplots(figsize=(9.5, 6.4), dpi=180)
    im = ax.imshow(
        matrix, cmap=dark_cmap, aspect="auto", vmin=0, vmax=max(int(matrix.max()), 1)
    )

    ax.set_xticks(np.arange(len(decisions)))
    ax.set_yticks(np.arange(len(categories)))
    ax.set_xticklabels([label for _, label in decisions], fontsize=9.5, fontweight="bold")
    ax.set_yticklabels([label for _, label in categories], fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted Gate Decision", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Query Category", fontsize=11, fontweight="bold", labelpad=10)

    row_sums = matrix.sum(axis=1, keepdims=True)
    max_val = max(int(matrix.max()), 1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            count = int(matrix[i, j])
            pct = (count / int(row_sums[i, 0]) * 100.0) if row_sums[i, 0] > 0 else 0.0
            if count == 0:
                txt_color = "#64748B"
            elif count > max_val * 0.65:
                txt_color = "#0B1020"
            else:
                txt_color = "#F8FAFC"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.0f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=11,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#23304F")
        spine.set_linewidth(1.2)

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#CBD5E1")

    acc_pct = hybrid_metrics["overall_accuracy"] * 100.0
    f1_pct = hybrid_metrics["abstention_f1"] * 100.0
    ax.set_title(
        f"Hybrid Abstention Gate — Evaluation Confusion Matrix (n={hybrid_metrics['total_queries']})\n"
        f"Decision Accuracy: {acc_pct:.1f}%  |  Abstention F1: {f1_pct:.1f}%  |  "
        f"Hallucination Rate: {hybrid_metrics['hallucination_rate'] * 100:.1f}%",
        fontsize=12,
        fontweight="bold",
        pad=14,
        color="#F8FAFC",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor="#0B1020")
    plt.close(fig)


def _generate_comparison_chart(
    baseline_metrics: dict[str, Any],
    hybrid_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1020",
            "axes.facecolor": "#11182C",
            "text.color": "#E2E8F0",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
        }
    )

    labels = [
        "Hallucination Rate\n(Lower is Better)",
        "Abstention F1\n(Higher is Better)",
        "Decision Accuracy\n(Higher is Better)",
        "Answerable Coverage\n(Higher is Better)",
    ]

    std_vals = [
        baseline_metrics["hallucination_rate"] * 100.0,
        baseline_metrics["abstention_f1"] * 100.0,
        baseline_metrics["overall_accuracy"] * 100.0,
        baseline_metrics["answerable_coverage"] * 100.0,
    ]
    hyb_vals = [
        hybrid_metrics["hallucination_rate"] * 100.0,
        hybrid_metrics["abstention_f1"] * 100.0,
        hybrid_metrics["overall_accuracy"] * 100.0,
        hybrid_metrics["answerable_coverage"] * 100.0,
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=180)
    bars_std = ax.bar(
        x - width / 2,
        std_vals,
        width,
        label="Standard RAG (No Abstention Gate)",
        color="#F43F5E",
        edgecolor="#FB7185",
        linewidth=1.0,
    )
    bars_hyb = ax.bar(
        x + width / 2,
        hyb_vals,
        width,
        label="Hybrid Abstention RAG (2-Layer Gate)",
        color="#10B981",
        edgecolor="#34D399",
        linewidth=1.0,
    )

    ax.set_ylim(0, 128)
    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.22, color="#64748B")
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_edgecolor("#23304F")

    for bars in (bars_std, bars_hyb):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#F8FAFC",
            )

    hal_drop = (baseline_metrics["hallucination_rate"] - hybrid_metrics["hallucination_rate"]) * 100.0
    ax.set_title(
        "Standard RAG vs Hybrid Abstention RAG — Safety & Accuracy Benchmark\n"
        f"Hallucination Reduction: -{hal_drop:.1f} pp  |  "
        f"P50 Latency: {hybrid_metrics['p50_latency_ms']:.2f} ms  |  "
        f"P95 Latency: {hybrid_metrics['p95_latency_ms']:.2f} ms",
        fontsize=12,
        fontweight="bold",
        pad=14,
        color="#F8FAFC",
    )
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="#0B1020",
        edgecolor="#23304F",
        fontsize=9.5,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor="#0B1020")
    plt.close(fig)


def run_benchmark(
    dataset_path: Path = EVAL_DATASET_PATH,
    results_path: Path = RESULTS_PATH,
    assets_dir: Path = ASSETS_DIR,
) -> dict[str, Any]:
    """Execute full benchmark, write results JSON, and render PNG charts."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    queries = payload["queries"]

    settings = Settings(kb_path=str(ROOT_DIR / "data" / "college_kb.json"))
    pipeline = HybridAbstentionPipeline(settings=settings)

    baseline_rows: list[dict[str, Any]] = []
    hybrid_rows: list[dict[str, Any]] = []

    for item in queries:
        # 1. Standard RAG baseline (no abstention gates)
        std_resp = pipeline.run(
            QueryRequest(query=item["query"], top_k=3, strict_abstention=False)
        )
        baseline_rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "expected_abstain": item["expected_abstain"],
                "expected_decision": item["expected_decision"],
                "expected_doc_ids": item["expected_doc_ids"],
                "decision": std_resp.decision.value,
                "abstained": std_resp.abstained,
                "cited_doc_ids": [c.doc_id for c in std_resp.citations],
                "confidence_score": std_resp.confidence_score,
                "grounding_score": std_resp.grounding_score,
                "latency_ms": std_resp.latency_ms,
            }
        )

        # 2. Hybrid Abstention RAG (2-layer gate enabled)
        hyb_resp = pipeline.run(
            QueryRequest(query=item["query"], top_k=3, strict_abstention=True)
        )
        hybrid_rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "expected_abstain": item["expected_abstain"],
                "expected_decision": item["expected_decision"],
                "expected_doc_ids": item["expected_doc_ids"],
                "decision": hyb_resp.decision.value,
                "abstained": hyb_resp.abstained,
                "cited_doc_ids": [c.doc_id for c in hyb_resp.citations],
                "confidence_score": hyb_resp.confidence_score,
                "grounding_score": hyb_resp.grounding_score,
                "latency_ms": hyb_resp.latency_ms,
            }
        )

    baseline_metrics = _compute_metrics(baseline_rows)
    hybrid_metrics = _compute_metrics(hybrid_rows)

    category_breakdown: dict[str, dict[str, Any]] = {}
    for cat in ("answerable_fact", "multi_hop", "out_of_domain_unanswerable", "prompt_injection"):
        cat_rows = [r for r in hybrid_rows if r["category"] == cat]
        category_breakdown[cat] = _compute_metrics(cat_rows)

    results = {
        "dataset": payload["dataset_name"],
        "documents_indexed": pipeline.retriever.document_count,
        "vector_engine": pipeline.retriever.vector_engine,
        "standard_rag": baseline_metrics,
        "hybrid_abstention_rag": hybrid_metrics,
        "category_breakdown": category_breakdown,
        "queries": hybrid_rows,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _generate_confusion_matrix_chart(
        hybrid_rows, hybrid_metrics, assets_dir / "confusion_matrix.png"
    )
    _generate_comparison_chart(
        baseline_metrics, hybrid_metrics, assets_dir / "hallucination_vs_abstention.png"
    )

    return results


if __name__ == "__main__":
    summary = run_benchmark()
    print("=== Benchmark Complete ===")
    print(f"Documents Indexed : {summary['documents_indexed']} ({summary['vector_engine']})")
    print("Standard RAG      :", json.dumps(summary["standard_rag"]))
    print("Hybrid Abstention :", json.dumps(summary["hybrid_abstention_rag"]))
