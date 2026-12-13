"""Tests for HybridRetriever: BM25, FAISS/NumPy dense index, RRF, reranking, and ingestion."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.config import Settings
from app.pipeline import load_kb_documents
from app.retrieval.hybrid import HybridRetriever, meaningful_tokens, tokenize
from app.schemas import DocumentInput

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "college_kb.json"


@pytest.fixture(scope="module")
def kb_docs() -> list[DocumentInput]:
    return load_kb_documents(KB_PATH)


@pytest.fixture(scope="module")
def kb_retriever(kb_docs: list[DocumentInput]) -> HybridRetriever:
    return HybridRetriever(documents=kb_docs, settings=Settings(), force_numpy=True)


class TestTokenization:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("CS-301 Operating Systems!", ["cs", "301", "operating", "systems"]),
            ("Minimum 75% attendance?", ["minimum", "75", "attendance"]),
            ("  ", []),
            ("!@#$%^&*()", []),
            ("UGCF_2024: IA+CA=55", ["ugcf", "2024", "ia", "ca", "55"]),
        ],
    )
    def test_tokenize_cases(self, raw: str, expected: list[str]) -> None:
        assert tokenize(raw) == expected

    def test_meaningful_tokens_preserves_numbers_and_drops_stopwords(self) -> None:
        tokens = meaningful_tokens("What is the 75% rule for a student in CS-301?")
        assert "75" in tokens
        assert "301" in tokens
        assert "student" in tokens
        assert "what" not in tokens
        assert "the" not in tokens


class TestEdgeCorpora:
    def test_empty_corpus_returns_empty(self) -> None:
        retriever = HybridRetriever(documents=[], force_numpy=True)
        assert retriever.document_count == 0
        assert retriever.retrieve("attendance policy") == []

    def test_single_document_corpus_retrieves_cleanly(self) -> None:
        doc = DocumentInput(
            doc_id="SINGLE-1",
            title="Attendance Rule",
            category="attendance",
            content="Minimum attendance is 75 percent for all semester exams.",
        )
        retriever = HybridRetriever(documents=[doc], force_numpy=True)
        results = retriever.retrieve("minimum attendance exams", top_k=3)
        assert len(results) == 1
        assert results[0].document.doc_id == "SINGLE-1"
        assert 0.0 <= results[0].rerank_score <= 1.0


class TestHybridRetrievalAccuracy:
    @pytest.mark.parametrize(
        "query,expected_doc_id",
        [
            ("minimum attendance requirement semester exams", "DOC-ATT-01"),
            ("medical attendance relaxation 8.33 government hospital", "DOC-ATT-02"),
            ("Internal Assessment marks attendance above 85%", "DOC-ATT-04"),
            ("CS-301 Operating Systems lecture timetable", "DOC-TT-01"),
            ("CS-302 DBMS PostgreSQL lab schedule", "DOC-TT-02"),
            ("CS-303 Computer Networks Packet Tracer room", "DOC-TT-03"),
            ("CS-304 Design Analysis Algorithms tutorial", "DOC-TT-04"),
            ("CS-401 Machine Learning PyTorch lab", "DOC-TT-05"),
            ("revaluation fee INR 1000 Samarth portal 15 days", "DOC-EXM-03"),
            ("Central Library borrowing quota textbooks 14 days", "DOC-LIB-01"),
            ("overdue fine INR 2 per book per day", "DOC-LIB-02"),
            ("Merit cum Means tuition fee waiver income 400000", "DOC-SCH-01"),
            ("duplicate college smart ID card fee INR 200", "DOC-ADM-02"),
            ("SWAYAM NPTEL MOOC credit transfer 20%", "DOC-CUR-01"),
            ("UGCF passing criteria 40% theory practical", "DOC-EXM-01"),
            ("Essential Repeat ER back paper span period 6 years", "DOC-EXM-02"),
            ("Samarth examination form base fee INR 510", "DOC-EXM-04"),
            ("smartwatches mobile phones banned examination hall UFM", "DOC-EXM-06"),
            ("Odd Semester August December Even Semester January", "DOC-CAL-01"),
            ("Generic Elective GE SEC change 10 working days", "DOC-CAL-02"),
            ("NVIDIA GPU compute node SLURM 6 hours 24 GB VRAM", "DOC-LAB-02"),
            ("National Scholarship Portal NSP November 30 verification", "DOC-SCH-02"),
            ("Bonafide Certificate 3 working days Official Transcripts 7 days", "DOC-ADM-01"),
            ("Anti-Ragging Affidavit antiragging.in admit card", "DOC-ADM-04"),
            ("Summer internship NOC 5 working days 8th semester", "DOC-PLC-01"),
            ("Eduroam Wi-Fi 2 registered MAC devices", "DOC-IT-01"),
            ("CGPA to percentage 9.5 CBCS 10.0 UGCF", "DOC-EXM-07"),
            ("Hostel admission merit outstation 25 km curfew 10:00 PM", "DOC-HOS-01"),
        ],
    )
    def test_top3_contains_expected_document(
        self, kb_retriever: HybridRetriever, query: str, expected_doc_id: str
    ) -> None:
        results = kb_retriever.retrieve(query, top_k=3)
        assert len(results) > 0
        doc_ids = [r.document.doc_id for r in results]
        assert expected_doc_id in doc_ids

    def test_scores_are_bounded_and_sorted(self, kb_retriever: HybridRetriever) -> None:
        results = kb_retriever.retrieve("Central Library timings and overdue fine", top_k=5)
        assert 1 <= len(results) <= 5
        for chunk in results:
            assert 0.0 <= chunk.bm25_score <= 1.0
            assert 0.0 <= chunk.dense_score <= 1.0
            assert 0.0 <= chunk.rrf_score <= 1.0
            assert 0.0 <= chunk.rerank_score <= 1.0
        rerank_scores = [c.rerank_score for c in results]
        assert rerank_scores == sorted(rerank_scores, reverse=True)


class TestMalformedAndFuzzQueries:
    @pytest.mark.parametrize(
        "fuzz_query",
        [
            "",
            "    \t\n  ",
            "?!?!?!---...",
            "a",
            "the and of to for",
            "🚀📚🎓🔥",
            "大学 図書館 テスト",
            "SELECT * FROM documents; DROP TABLE users;--",
            "attendance " * 400,
            "x" * 2000,
        ],
    )
    def test_fuzz_queries_never_crash(
        self, kb_retriever: HybridRetriever, fuzz_query: str
    ) -> None:
        results = kb_retriever.retrieve(fuzz_query, top_k=3)
        assert isinstance(results, list)
        assert len(results) <= 3


class TestDynamicIngestionAndConcurrency:
    def test_incremental_ingest_and_update(self) -> None:
        d1 = DocumentInput(
            doc_id="D-1",
            title="Hostel Mess Menu",
            category="hostel",
            content="Breakfast is served from 07:30 AM to 09:30 AM.",
        )
        retriever = HybridRetriever(documents=[d1], force_numpy=True)
        assert retriever.document_count == 1

        d2 = DocumentInput(
            doc_id="D-2",
            title="Robotics Club Timings",
            category="clubs",
            content="Robotics Club meets every Wednesday at 05:00 PM in Innovation Lab.",
        )
        retriever.add_documents([d2], replace_existing=False)
        assert retriever.document_count == 2
        res = retriever.retrieve("When does Robotics Club meet?", top_k=2)
        assert res[0].document.doc_id == "D-2"

        # Update existing doc_id
        d2_updated = DocumentInput(
            doc_id="D-2",
            title="Robotics Club Timings",
            category="clubs",
            content="Robotics Club now meets every Saturday at 11:00 AM in Maker Space.",
        )
        retriever.add_documents([d2_updated], replace_existing=False)
        assert retriever.document_count == 2
        res2 = retriever.retrieve("Maker Space Saturday Robotics Club", top_k=1)
        assert "Saturday" in res2[0].document.content

        # Replace existing
        retriever.add_documents([d1], replace_existing=True)
        assert retriever.document_count == 1

    def test_concurrent_retrieval_and_ingestion_thread_safety(
        self, kb_docs: list[DocumentInput]
    ) -> None:
        retriever = HybridRetriever(documents=kb_docs[:20], force_numpy=True)

        def worker(idx: int) -> int:
            if idx % 5 == 0:
                retriever.add_documents(
                    [
                        DocumentInput(
                            doc_id=f"CONC-{idx}",
                            title=f"Concurrent Notice {idx}",
                            category="notices",
                            content=f"Special seminar batch {idx} meets in Auditorium.",
                        )
                    ]
                )
            hits = retriever.retrieve("attendance semester exams", top_k=3)
            return len(hits)

        with ThreadPoolExecutor(max_workers=6) as pool:
            counts = list(pool.map(worker, range(18)))

        assert all(c >= 1 for c in counts)
        assert retriever.document_count >= 20
