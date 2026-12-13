"""Deterministic Citation-Grounded Extractive Synthesizer + Optional BYOK LLM Client."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

import httpx

from app.config import Settings, get_settings
from app.retrieval.hybrid import RetrievedChunk, meaningful_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class GenerationResult:
    """Generated candidate answer and backend identifier."""

    answer: str
    backend_used: str


class GroundedResponder:
    """Synthesizes citation-grounded answers using extractive mode or optional BYOK LLM."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def build_extractive_answer(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        max_sentences: int = 3,
    ) -> GenerationResult:
        """Select highest-relevance non-redundant sentences from retrieved chunks with citations."""
        if not chunks:
            return GenerationResult(answer="", backend_used="extractive")

        q_tokens = set(meaningful_tokens(query))
        scored_sentences: list[tuple[float, str, str]] = []

        for chunk_rank, chunk in enumerate(chunks):
            doc = chunk.document
            sentences = [
                s.strip()
                for s in _SENTENCE_SPLIT_RE.split(doc.content)
                if len(s.strip()) >= 15
            ]
            if not sentences:
                sentences = [doc.content.strip()]

            title_tokens = set(meaningful_tokens(doc.title))
            for sent in sentences:
                s_tokens = set(meaningful_tokens(sent))
                if not s_tokens:
                    continue

                q_hit_count = len(q_tokens & s_tokens)
                q_cov = q_hit_count / max(len(q_tokens), 1)
                title_bonus = 0.12 if (q_tokens & title_tokens) else 0.0
                # Prefer sentences containing concrete numbers/facts when query asks rules/dates/fees
                fact_bonus = 0.06 if re.search(r"\d", sent) else 0.0
                rank_weight = 1.0 / (1.0 + 0.25 * chunk_rank)

                score = (0.55 * q_cov + 0.35 * chunk.rerank_score + title_bonus + fact_bonus) * rank_weight
                scored_sentences.append((score, doc.doc_id, sent))

        if not scored_sentences:
            top_doc = chunks[0].document
            snippet = top_doc.content.strip()[:300]
            return GenerationResult(
                answer=f"{snippet} [{top_doc.doc_id}]",
                backend_used="extractive",
            )

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, str]] = []
        seen_normalized: set[str] = set()
        used_docs: set[str] = set()

        # First pass: encourage multi-document synthesis if a second doc adds new query coverage
        for _, doc_id, sent in scored_sentences:
            norm = re.sub(r"\W+", " ", sent.lower()).strip()
            if norm in seen_normalized:
                continue
            if len(selected) == 1 and doc_id in used_docs:
                # Look ahead briefly to see if another doc has a high-scoring sentence
                alt = next(
                    (
                        (d_id, s)
                        for sc, d_id, s in scored_sentences
                        if d_id != doc_id
                        and re.sub(r"\W+", " ", s.lower()).strip() not in seen_normalized
                        and sc >= scored_sentences[0][0] * 0.60
                    ),
                    None,
                )
                if alt is not None:
                    alt_norm = re.sub(r"\W+", " ", alt[1].lower()).strip()
                    seen_normalized.add(alt_norm)
                    used_docs.add(alt[0])
                    selected.append(alt)
                    if len(selected) >= max_sentences:
                        break
                    continue

            seen_normalized.add(norm)
            used_docs.add(doc_id)
            selected.append((doc_id, sent))
            if len(selected) >= max_sentences:
                break

        formatted_parts = [f"{sent.rstrip('.')} [{doc_id}]." for doc_id, sent in selected]
        return GenerationResult(
            answer=" ".join(formatted_parts),
            backend_used="extractive",
        )

    def generate(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        use_byok_llm: bool = False,
    ) -> GenerationResult:
        """Generate grounded answer; falls back deterministically to extractive mode on error."""
        if not chunks:
            return GenerationResult(answer="", backend_used="extractive")

        if use_byok_llm:
            if self.settings.groq_api_key:
                llm_text = self._call_groq(query, chunks)
                if llm_text:
                    return GenerationResult(answer=llm_text, backend_used="byok_groq")
                extractive = self.build_extractive_answer(query, chunks)
                return GenerationResult(
                    answer=extractive.answer,
                    backend_used="extractive_fallback",
                )
            if self.settings.gemini_api_key:
                llm_text = self._call_gemini(query, chunks)
                if llm_text:
                    return GenerationResult(answer=llm_text, backend_used="byok_gemini")
                extractive = self.build_extractive_answer(query, chunks)
                return GenerationResult(
                    answer=extractive.answer,
                    backend_used="extractive_fallback",
                )

        return self.build_extractive_answer(query, chunks)

    def _build_grounded_prompt(self, query: str, chunks: Sequence[RetrievedChunk]) -> str:
        context_blocks = "\n".join(
            f"[{c.document.doc_id}] ({c.document.title}): {c.document.content}"
            for c in chunks
        )
        return (
            "Answer the user question strictly using ONLY the provided context snippets. "
            "Cite source IDs in brackets like [DOC-ID]. Do not invent numbers, policies, or facts.\n\n"
            f"Context:\n{context_blocks}\n\nQuestion: {query}\nAnswer:"
        )

    def _call_groq(self, query: str, chunks: Sequence[RetrievedChunk]) -> Optional[str]:
        """Call Groq OpenAI-compatible chat completions endpoint with strict timeout."""
        prompt = self._build_grounded_prompt(query, chunks)
        try:
            with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                resp = client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.settings.groq_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.settings.groq_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 256,
                    },
                )
            if resp.status_code != 200:
                return None
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            return text or None
        except Exception:
            return None

    def _call_gemini(self, query: str, chunks: Sequence[RetrievedChunk]) -> Optional[str]:
        """Call Gemini generateContent endpoint with strict timeout."""
        prompt = self._build_grounded_prompt(query, chunks)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        try:
            with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                resp = client.post(
                    url,
                    params={"key": self.settings.gemini_api_key},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
                    },
                )
            if resp.status_code != 200:
                return None
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return text or None
        except Exception:
            return None
