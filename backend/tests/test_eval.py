import asyncio
import json

import pytest

from evaluation import metrics
from evaluation.run_eval import evaluate, summarize

CHUNKS = {"a.md#0": "Staff get 12 days of casual leave.", "a.md#1": "Sick leave needs a certificate.", "b.md#0": "Other 12 days"}


def test_metrics():
    assert metrics.gold_ids(CHUNKS, "a.md", "12  DAYS of casual") == {"a.md#0"}
    assert metrics.answer_correct("You get twelve days [a.md#0]", ["12|twelve"])
    assert not metrics.answer_correct("Not sure", ["12"])
    assert metrics.cited_ids("see [a.md#0] and [b.md#3]") == {"a.md#0", "b.md#3"}
    trace = [{"tool": "search_documents", "output": json.dumps([{"id": "a.md#1"}])}, {"tool": "check_relevance", "output": "x"}]
    assert metrics.retrieved_ids(trace) == ["a.md#1"]


def test_evaluate_and_summary():
    questions = [
        {"question": "q1", "expected_doc": "a.md", "evidence": "12 days", "must_contain": ["12"]},
        {"question": "q2", "answerable": False},
    ]
    good = {"answer": "12 days [a.md#0]", "trace": [{"tool": "search_documents", "output": json.dumps([{"id": "a.md#0"}])}]}
    weak = {"answer": "Unknown [b.md#0]", "retrieved": ["b.md#0"]}

    async def agent(q):
        return good if q == "q1" else {"answer": "Not in the documents.", "trace": []}

    rows = asyncio.run(evaluate(questions, CHUNKS, agent, lambda q: weak))
    assert rows[0]["agent"]["hit"] and rows[0]["agent"]["correct"] and rows[0]["agent"]["cited"]
    assert not rows[0]["baseline"]["hit"] and rows[1]["agent"]["abstained"] and not rows[1]["baseline"]["abstained"]
    assert "1/1 (100%)" in summarize(rows)


def test_bad_evidence_fails_loudly():
    bad = [{"question": "q", "expected_doc": "a.md", "evidence": "nonexistent phrase", "must_contain": ["x"]}]
    with pytest.raises(ValueError):
        asyncio.run(evaluate(bad, CHUNKS, None, None))


def test_error_is_recorded_not_counted_as_answer():
    async def boom(q):
        raise RuntimeError("rate limited")

    q = [{"question": "q", "expected_doc": "a.md", "evidence": "12 days", "must_contain": ["12"]}]
    rows = asyncio.run(evaluate(q, CHUNKS, boom, lambda q: {"answer": "12 [a.md#0]", "retrieved": ["a.md#0"]}))
    assert rows[0]["agent"]["error"] == "rate limited" and "WARNING" in summarize(rows)


def test_ablation_runs_every_mode():
    from evaluation.retrieval_ablation import ablate
    from retriever import get_retriever

    questions = [{"question": "How many casual leave days?", "expected_doc": "leave_policy.md", "evidence": "12 days of casual leave"}]
    result = ablate(questions, get_retriever())
    assert set(result) == {"bm25", "dense", "hybrid", "hybrid_rerank"} and result["hybrid_rerank"]["hits"] == 1
