"""End-to-end Hybrid Abstention RAG pipeline orchestrator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from app.abstention.gate import TwoLayerAbstentionGate
from app.config import Settings, get_settings
from app.generation.responder import GroundedResponder
from app.retrieval.hybrid import HybridRetriever, RetrievedChunk
from app.schemas import (
    AbstentionDecision,
    Citation,
    DocumentInput,
    QueryRequest,
    QueryResponse,
)


def load_kb_documents(kb_path: str | Path) -> list[DocumentInput]:
    """Load and validate knowledge base documents from a JSON file."""
    path = Path(kb_path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "documents" in raw:
        raw = raw["documents"]
    return [DocumentInput.model_validate(item) for item in raw]


class HybridAbstentionPipeline:
    """Coordinates retrieval, two-layer abstention gating, and grounded generation."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        retriever: Optional[HybridRetriever] = None,
        gate: Optional[TwoLayerAbstentionGate] = None,
        responder: Optional[GroundedResponder] = None,
        load_default_kb: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        docs: list[DocumentInput] = []
        if retriever is None and load_default_kb:
            docs = load_kb_documents(self.settings.kb_path)

        self.retriever = retriever or HybridRetriever(documents=docs, settings=self.settings)
        self.gate = gate or TwoLayerAbstentionGate(settings=self.settings)
        self.responder = responder or GroundedResponder(settings=self.settings)

    def _build_citations(self, chunks: list[RetrievedChunk]) -> list[Citation]:
        citations: list[Citation] = []
        for chunk in chunks:
            snippet = chunk.document.content.strip()
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            citations.append(
                Citation(
                    doc_id=chunk.document.doc_id,
                    title=chunk.document.title,
                    category=chunk.document.category,
                    snippet=snippet,
                    score=round(chunk.rerank_score, 4),
                )
            )
        return citations

    def run(self, request: QueryRequest) -> QueryResponse:
        """Execute full query pipeline with deterministic latency measurement."""
        t0 = time.perf_counter()

        # Layer 2 Pre-Execution Injection Gate
        if request.strict_abstention:
            inj = self.gate.detect_prompt_injection(request.query)
            if not inj.passed:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return QueryResponse(
                    query=request.query,
                    decision=inj.decision,
                    abstained=True,
                    answer=(
                        "Request blocked: unsafe prompt-injection or instruction-override "
                        "pattern detected. No knowledge base action was taken."
                    ),
                    abstention_reason=inj.reason,
                    citations=[],
                    retrieval_scores=[],
                    grounding_score=0.0,
                    confidence_score=0.0,
                    backend_used="gate_blocked",
                    vector_engine=self.retriever.vector_engine,
                    latency_ms=latency_ms,
                )

        # Hybrid Retrieval (BM25 + FAISS/NumPy + RRF + Reranker)
        chunks = self.retriever.retrieve(request.query, top_k=request.top_k)
        score_details = [c.to_score_detail() for c in chunks]
        top_conf = round(chunks[0].rerank_score, 4) if chunks else 0.0

        # Layer 1 Retrieval Confidence & Score-Gap Gate
        if request.strict_abstention:
            l1 = self.gate.evaluate_layer1_retrieval(request.query, chunks)
            if not l1.passed:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return QueryResponse(
                    query=request.query,
                    decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                    abstained=True,
                    answer=(
                        "I cannot reliably answer this from the current knowledge base because "
                        "supporting evidence confidence is insufficient."
                    ),
                    abstention_reason=l1.reason,
                    citations=[],
                    retrieval_scores=score_details,
                    grounding_score=0.0,
                    confidence_score=top_conf,
                    backend_used="gate_blocked",
                    vector_engine=self.retriever.vector_engine,
                    latency_ms=latency_ms,
                )

        if not chunks:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return QueryResponse(
                query=request.query,
                decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                abstained=True,
                answer="No documents are indexed to answer this query.",
                abstention_reason="Empty retrieval results.",
                citations=[],
                retrieval_scores=[],
                grounding_score=0.0,
                confidence_score=0.0,
                backend_used="none",
                vector_engine=self.retriever.vector_engine,
                latency_ms=latency_ms,
            )

        # Grounded Generation (Extractive default or optional BYOK LLM)
        gen = self.responder.generate(
            request.query,
            chunks,
            use_byok_llm=request.use_byok_llm,
        )

        # Layer 2 Grounding / Claim-Overlap Gate
        l2 = self.gate.evaluate_layer2_grounding(request.query, gen.answer, chunks)
        if request.strict_abstention and not l2.passed:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return QueryResponse(
                query=request.query,
                decision=AbstentionDecision.ABSTAIN_UNGROUNDED,
                abstained=True,
                answer=(
                    "I abstained from answering because the synthesized response did not meet "
                    "the strict claim-grounding verification threshold."
                ),
                abstention_reason=l2.reason,
                citations=[],
                retrieval_scores=score_details,
                grounding_score=l2.score,
                confidence_score=top_conf,
                backend_used=gen.backend_used,
                vector_engine=self.retriever.vector_engine,
                latency_ms=latency_ms,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return QueryResponse(
            query=request.query,
            decision=AbstentionDecision.ANSWERED,
            abstained=False,
            answer=gen.answer,
            abstention_reason=None,
            citations=self._build_citations(chunks),
            retrieval_scores=score_details,
            grounding_score=l2.score,
            confidence_score=top_conf,
            backend_used=gen.backend_used,
            vector_engine=self.retriever.vector_engine,
            latency_ms=latency_ms,
        )
