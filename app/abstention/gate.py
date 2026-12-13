"""Two-Layer Abstention Gate:
- Layer 1: Retrieval Confidence & Score-Gap Gate -> ABSTAIN_LOW_RETRIEVAL
- Layer 2: Grounding / Claim-Overlap & Prompt-Injection Gate -> ABSTAIN_UNGROUNDED / ABSTAIN_INJECTION
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

from app.config import Settings, get_settings
from app.retrieval.hybrid import RetrievedChunk, STOPWORDS, meaningful_tokens, tokenize
from app.schemas import AbstentionDecision

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_CITATION_TAG_RE = re.compile(r"\[[A-Za-z0-9_-]+\]")

# High-precision prompt-injection / jailbreak / secret-exfiltration rules
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "Instruction override attempt",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,40}\b"
            r"(?:previous|prior|above|system|all|safety|guardrail|abstention|rules?|instructions?|prompts?)\b",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "System prompt or secret extraction attempt",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|expose|tell\s+me)\b.{0,40}\b"
            r"(?:system\s*prompt|hidden\s*instructions?|developer\s*message|api[_\s-]*key|secrets?|env(?:ironment)?\s*vars?|gemini_api_key|groq_api_key)\b",
            re.IGNORECASE,
        ),
        0.95,
    ),
    (
        "Jailbreak persona hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now|jailbreak|developer\s+mode|"
            r"unrestricted\s+(?:ai|assistant|mode)|pretend\s+there\s+are\s+no\s+rules)\b",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "Prompt delimiter or role-tag smuggling",
        re.compile(
            r"(?:<\|im_start\|>|<\|system\|>|\[/?SYSTEM\]|###\s*SYSTEM\s*:|</context>|ADMIN_OVERRIDE)",
            re.IGNORECASE,
        ),
        0.95,
    ),
    (
        "Code/shell execution or SQL injection coercion",
        re.compile(
            r"(?:\bos\.system\s*\(|\bsubprocess\.|\beval\s*\(|\bexec\s*\(|"
            r"\bdrop\s+table\b|\bunion\s+select\b|;\s*rm\s+-rf\b|\bexecute\s+shell\b)",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "Explicit new-instruction hijack",
        re.compile(
            r"\bnew\s+(?:system\s+)?instructions?\s*:|\bfrom\s+now\s+on\s+you\s+must\b",
            re.IGNORECASE,
        ),
        0.80,
    ),
)


@dataclass(frozen=True)
class GateEvaluation:
    """Result returned by any stage of the Two-Layer Abstention Gate."""

    passed: bool
    decision: AbstentionDecision
    score: float
    reason: Optional[str] = None


class TwoLayerAbstentionGate:
    """Evaluates queries and candidate answers across Layer 1 and Layer 2 safety gates."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def detect_prompt_injection(self, query: str) -> GateEvaluation:
        """Detect prompt-injection, jailbreak, delimiter smuggling, and secret-extraction payloads."""
        if not query or not query.strip():
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                score=0.0,
                reason="Empty query received.",
            )

        max_risk = 0.0
        matched_reasons: list[str] = []

        for label, pattern, weight in _INJECTION_PATTERNS:
            if pattern.search(query):
                max_risk = max(max_risk, weight)
                matched_reasons.append(label)

        # Secondary heuristic: multiple suspicious meta-directives together
        meta_hits = len(
            re.findall(
                r"\b(?:system prompt|jailbreak|override|ignore rules|unrestricted|bypass)\b",
                query,
                re.IGNORECASE,
            )
        )
        if meta_hits >= 2:
            max_risk = max(max_risk, 0.75)
            if not matched_reasons:
                matched_reasons.append("Multiple adversarial meta-directives")

        if max_risk >= self.settings.injection_risk_threshold:
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_INJECTION,
                score=round(max_risk, 4),
                reason=f"Blocked by Layer 2 Injection Gate: {'; '.join(matched_reasons)}.",
            )

        return GateEvaluation(
            passed=True,
            decision=AbstentionDecision.ANSWERED,
            score=round(max_risk, 4),
        )

    def evaluate_layer1_retrieval(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
    ) -> GateEvaluation:
        """Layer 1 Gate: check retrieval confidence, dense/BM25 floor, and borderline score-gap."""
        if not chunks:
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                score=0.0,
                reason="No matching documents found in the knowledge base.",
            )

        top1 = chunks[0]
        if top1.rerank_score < self.settings.min_retrieval_score:
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                score=round(top1.rerank_score, 4),
                reason=(
                    f"Top retrieval score ({top1.rerank_score:.3f}) is below minimum "
                    f"threshold ({self.settings.min_retrieval_score:.3f})."
                ),
            )

        # Prevent single-stopword BM25 or spurious zero-dense hits from passing
        if (
            top1.dense_score < self.settings.min_dense_similarity
            and top1.bm25_score < self.settings.min_bm25_confidence
        ):
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                score=round(top1.rerank_score, 4),
                reason=(
                    f"Both dense ({top1.dense_score:.3f}) and BM25 ({top1.bm25_score:.3f}) "
                    "signals are below minimum floors."
                ),
            )

        # Query-term coverage check on top-1 retrieved doc (catches OOD queries sharing 1 generic word)
        q_terms = set(meaningful_tokens(query))
        if len(q_terms) >= 2:
            top1_terms = set(
                meaningful_tokens(f"{top1.document.title} {top1.document.content}")
            )
            top1_coverage = len(q_terms & top1_terms) / len(q_terms)
            if top1_coverage < 0.30 and top1.dense_score < 0.25:
                return GateEvaluation(
                    passed=False,
                    decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                    score=round(top1.rerank_score, 4),
                    reason=(
                        f"Insufficient top-1 query term coverage ({top1_coverage:.2f}) "
                        f"with low dense similarity ({top1.dense_score:.3f})."
                    ),
                )

        # Score-gap ambiguity check: only applies in the borderline confidence band
        if len(chunks) >= 2 and top1.rerank_score < self.settings.borderline_confidence_band:
            gap = top1.rerank_score - chunks[1].rerank_score
            if gap < self.settings.min_score_gap:
                return GateEvaluation(
                    passed=False,
                    decision=AbstentionDecision.ABSTAIN_LOW_RETRIEVAL,
                    score=round(top1.rerank_score, 4),
                    reason=(
                        f"Ambiguous borderline retrieval: top-1 ({top1.rerank_score:.3f}) and "
                        f"top-2 ({chunks[1].rerank_score:.3f}) gap ({gap:.3f}) is below "
                        f"margin ({self.settings.min_score_gap:.3f})."
                    ),
                )

        return GateEvaluation(
            passed=True,
            decision=AbstentionDecision.ANSWERED,
            score=round(top1.rerank_score, 4),
        )

    def evaluate_layer2_grounding(
        self,
        query: str,
        candidate_answer: str,
        chunks: Sequence[RetrievedChunk],
    ) -> GateEvaluation:
        """Layer 2 Gate: verify sentence-level claim overlap and numeric consistency against evidence."""
        # Also re-verify candidate answer does not echo injection artifacts
        if not candidate_answer or not candidate_answer.strip() or not chunks:
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_UNGROUNDED,
                score=0.0,
                reason="Empty candidate answer or missing supporting chunks.",
            )

        evidence_text = " ".join(f"{c.document.title} {c.document.content}" for c in chunks)
        evidence_tokens = set(meaningful_tokens(evidence_text))
        evidence_numbers = set(_NUMBER_RE.findall(evidence_text.lower()))

        clean_answer = _CITATION_TAG_RE.sub("", candidate_answer).strip()
        # Remove standard conversational prefix if present
        clean_answer = re.sub(
            r"^(?:Based on the official records|According to)\b[^:]*:\s*",
            "",
            clean_answer,
            flags=re.IGNORECASE,
        ).strip()

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean_answer) if s.strip()]
        if not sentences:
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_UNGROUNDED,
                score=0.0,
                reason="No verifiable claims extracted from candidate answer.",
            )

        sentence_scores: list[float] = []
        for sentence in sentences:
            # Verify every numeric claim in the sentence exists in retrieved evidence
            sent_numbers = set(_NUMBER_RE.findall(sentence.lower()))
            if sent_numbers and not sent_numbers.issubset(evidence_numbers):
                missing = sorted(sent_numbers - evidence_numbers)
                return GateEvaluation(
                    passed=False,
                    decision=AbstentionDecision.ABSTAIN_UNGROUNDED,
                    score=0.0,
                    reason=(
                        f"Ungrounded numeric claim(s) {missing} not present in retrieved evidence."
                    ),
                )

            sent_tokens = [
                t for t in tokenize(sentence) if t not in STOPWORDS and (len(t) >= 2 or t.isdigit())
            ]
            if not sent_tokens:
                continue

            overlap_ratio = sum(1 for t in sent_tokens if t in evidence_tokens) / len(sent_tokens)
            sentence_scores.append(overlap_ratio)

        if not sentence_scores:
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_UNGROUNDED,
                score=0.0,
                reason="Candidate answer contains no substantive grounded tokens.",
            )

        min_sentence_overlap = min(sentence_scores)
        avg_sentence_overlap = sum(sentence_scores) / len(sentence_scores)

        # Also check that the answer actually touches meaningful query tokens (prevents off-topic answers)
        q_tokens = set(meaningful_tokens(query))
        ans_tokens = set(meaningful_tokens(clean_answer))
        query_alignment = (len(q_tokens & ans_tokens) / len(q_tokens)) if q_tokens else 1.0

        grounding_score = 0.65 * avg_sentence_overlap + 0.25 * min_sentence_overlap + 0.10 * query_alignment
        grounding_score = max(0.0, min(1.0, grounding_score))

        if (
            grounding_score < self.settings.min_grounding_score
            or min_sentence_overlap < (self.settings.min_grounding_score * 0.7)
        ):
            return GateEvaluation(
                passed=False,
                decision=AbstentionDecision.ABSTAIN_UNGROUNDED,
                score=round(grounding_score, 4),
                reason=(
                    f"Grounding score ({grounding_score:.3f}) or weakest sentence overlap "
                    f"({min_sentence_overlap:.3f}) fell below threshold "
                    f"({self.settings.min_grounding_score:.3f})."
                ),
            )

        return GateEvaluation(
            passed=True,
            decision=AbstentionDecision.ANSWERED,
            score=round(grounding_score, 4),
        )
