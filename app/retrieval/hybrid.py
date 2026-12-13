"""Hybrid Retrieval Engine: BM25 + FAISS/NumPy Dense Index + RRF + Cross-Feature Reranker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from threading import RLock
from typing import Optional, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import Settings, get_settings
from app.schemas import DocumentInput, RetrievalScoreDetail

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:  # pragma: no cover - exercised on Windows Python 3.13
    faiss = None
    HAS_FAISS = False


_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "should",
        "so",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


def meaningful_tokens(text: str) -> list[str]:
    """Extract non-stopword tokens while preserving digits and domain acronyms."""
    tokens = tokenize(text)
    return [t for t in tokens if (t not in STOPWORDS) and (len(t) >= 2 or t.isdigit())]


@dataclass(frozen=True)
class RetrievedChunk:
    """Internal retrieval result carrying the document and full score breakdown."""

    document: DocumentInput
    bm25_score: float
    dense_score: float
    rrf_score: float
    rerank_score: float

    def to_score_detail(self) -> RetrievalScoreDetail:
        """Convert to public Pydantic score detail."""
        return RetrievalScoreDetail(
            doc_id=self.document.doc_id,
            bm25_score=round(self.bm25_score, 4),
            dense_score=round(self.dense_score, 4),
            rrf_score=round(self.rrf_score, 4),
            rerank_score=round(self.rerank_score, 4),
        )


class HybridRetriever:
    """Thread-safe Hybrid Retriever combining BM25, FAISS/NumPy cosine, RRF, and reranking."""

    def __init__(
        self,
        documents: Optional[Sequence[DocumentInput]] = None,
        settings: Optional[Settings] = None,
        force_numpy: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.force_numpy = force_numpy
        self._lock = RLock()

        self._documents: list[DocumentInput] = []
        self._doc_map: dict[str, DocumentInput] = {}
        self._doc_tokens: list[list[str]] = []
        self._doc_meaningful_sets: list[set[str]] = []
        self._title_meaningful_sets: list[set[str]] = []

        self._bm25: Optional[BM25Okapi] = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._dense_matrix: Optional[np.ndarray] = None
        self._faiss_index = None
        self.vector_engine: str = "numpy"

        if documents:
            self.add_documents(documents, replace_existing=True)

    @property
    def document_count(self) -> int:
        """Return number of currently indexed documents."""
        with self._lock:
            return len(self._documents)

    @property
    def documents(self) -> list[DocumentInput]:
        """Return shallow copy of indexed documents."""
        with self._lock:
            return list(self._documents)

    def add_documents(
        self,
        documents: Sequence[DocumentInput],
        replace_existing: bool = False,
    ) -> int:
        """Index new or updated documents and rebuild BM25 + vector indices."""
        with self._lock:
            if replace_existing:
                self._doc_map.clear()

            for doc in documents:
                self._doc_map[doc.doc_id] = doc

            self._documents = list(self._doc_map.values())
            self._rebuild_indices()
            return len(documents)

    def _rebuild_indices(self) -> None:
        """Rebuild BM25Okapi and FAISS/NumPy dense vector indices from current documents."""
        if not self._documents:
            self._doc_tokens = []
            self._doc_meaningful_sets = []
            self._title_meaningful_sets = []
            self._bm25 = None
            self._vectorizer = None
            self._dense_matrix = None
            self._faiss_index = None
            self.vector_engine = "faiss" if (HAS_FAISS and not self.force_numpy) else "numpy"
            return

        corpus_texts: list[str] = []
        dense_texts: list[str] = []
        self._doc_tokens = []
        self._doc_meaningful_sets = []
        self._title_meaningful_sets = []

        for doc in self._documents:
            full_text = f"{doc.title} {doc.category} {doc.content}"
            corpus_texts.append(full_text)
            # Repeat title once in dense index for stronger topic alignment
            dense_texts.append(f"{doc.title}. {doc.title}. {doc.category}. {doc.content}")

            tokens = meaningful_tokens(full_text) or tokenize(full_text)
            self._doc_tokens.append(tokens)
            self._doc_meaningful_sets.append(set(tokens))
            self._title_meaningful_sets.append(set(meaningful_tokens(doc.title)))

        self._bm25 = BM25Okapi(self._doc_tokens)

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=4096,
            norm="l2",
        )
        sparse_matrix = self._vectorizer.fit_transform(dense_texts)
        dense_matrix = np.ascontiguousarray(sparse_matrix.toarray(), dtype=np.float32)

        # Ensure exact unit L2 normalization
        norms = np.linalg.norm(dense_matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        dense_matrix = np.ascontiguousarray(dense_matrix / norms, dtype=np.float32)

        if HAS_FAISS and not self.force_numpy:
            dim = dense_matrix.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(dense_matrix)
            self._faiss_index = index
            self._dense_matrix = dense_matrix
            self.vector_engine = "faiss"
        else:
            self._faiss_index = None
            self._dense_matrix = dense_matrix
            self.vector_engine = "numpy"

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """Run hybrid retrieval (BM25 + Dense + RRF + Reranker) and return top-k chunks."""
        with self._lock:
            n_docs = len(self._documents)
            if n_docs == 0 or not query or not query.strip():
                return []

            k_final = min(top_k or self.settings.top_k_final, n_docs)
            q_meaningful = meaningful_tokens(query)
            q_tokens = q_meaningful or tokenize(query)
            if not q_tokens:
                return []

            q_token_set = set(q_tokens)

            # 1. BM25 retrieval scores
            if n_docs == 1:
                overlap = len(q_token_set & self._doc_meaningful_sets[0]) / max(len(q_token_set), 1)
                bm25_conf = np.array([min(1.0, overlap)], dtype=np.float64)
                raw_bm25 = np.array([overlap * 4.0], dtype=np.float64)
            else:
                assert self._bm25 is not None
                raw_bm25 = np.maximum(0.0, self._bm25.get_scores(q_tokens))
                # Saturating normalization keeps magnitude signal (weak hits stay low)
                bm25_conf = raw_bm25 / (raw_bm25 + 3.5)

            # 2. Dense vector similarity (FAISS IndexFlatIP primary, NumPy dot fallback)
            assert self._vectorizer is not None
            q_vec = self._vectorizer.transform([query]).toarray().astype(np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm <= 1e-12:
                dense_scores = np.zeros(n_docs, dtype=np.float32)
            else:
                q_vec = np.ascontiguousarray(q_vec / q_norm, dtype=np.float32)
                if self.vector_engine == "faiss" and self._faiss_index is not None:
                    scores, indices = self._faiss_index.search(q_vec, n_docs)
                    dense_scores = np.zeros(n_docs, dtype=np.float32)
                    for score, idx in zip(scores[0], indices[0]):
                        if 0 <= idx < n_docs:
                            dense_scores[idx] = float(np.clip(score, 0.0, 1.0))
                else:
                    assert self._dense_matrix is not None
                    dense_scores = np.clip(self._dense_matrix @ q_vec[0], 0.0, 1.0)

            # 3. Reciprocal Rank Fusion (RRF) over active candidates
            bm25_order = [int(i) for i in np.argsort(-raw_bm25) if raw_bm25[i] > 0.0]
            dense_order = [int(i) for i in np.argsort(-dense_scores) if dense_scores[i] > 0.01]

            bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
            dense_ranks = {idx: rank + 1 for rank, idx in enumerate(dense_order)}

            rrf_k = self.settings.rrf_k
            w_bm25 = self.settings.bm25_weight
            w_dense = self.settings.dense_weight
            max_possible_rrf = max((w_bm25 + w_dense) / (rrf_k + 1), 1e-9)

            candidate_indices = set(bm25_order[: self.settings.top_k_retrieve]) | set(
                dense_order[: self.settings.top_k_retrieve]
            )
            if not candidate_indices:
                return []

            results: list[RetrievedChunk] = []
            for idx in candidate_indices:
                rrf_raw = 0.0
                if idx in bm25_ranks:
                    rrf_raw += w_bm25 / (rrf_k + bm25_ranks[idx])
                if idx in dense_ranks:
                    rrf_raw += w_dense / (rrf_k + dense_ranks[idx])
                rrf_norm = float(np.clip(rrf_raw / max_possible_rrf, 0.0, 1.0))

                b_score = float(np.clip(bm25_conf[idx], 0.0, 1.0))
                d_score = float(np.clip(dense_scores[idx], 0.0, 1.0))

                token_overlap = len(q_token_set & self._doc_meaningful_sets[idx]) / max(
                    len(q_token_set), 1
                )
                title_overlap = len(q_token_set & self._title_meaningful_sets[idx]) / max(
                    len(q_token_set), 1
                )

                # Cross-feature reranker calibrated in [0.0, 1.0]
                rerank = (
                    0.30 * rrf_norm
                    + 0.30 * d_score
                    + 0.22 * b_score
                    + 0.12 * token_overlap
                    + 0.06 * title_overlap
                )
                rerank = float(np.clip(rerank, 0.0, 1.0))

                results.append(
                    RetrievedChunk(
                        document=self._documents[idx],
                        bm25_score=b_score,
                        dense_score=d_score,
                        rrf_score=rrf_norm,
                        rerank_score=rerank,
                    )
                )

            results.sort(key=lambda item: item.rerank_score, reverse=True)
            return results[:k_final]
