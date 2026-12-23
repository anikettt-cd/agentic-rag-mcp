"""Retrieval only (no LLM, no API key): how much does each pipeline stage help?
Run: python -m evaluation.retrieval_ablation"""
import argparse
import json
from pathlib import Path

from evaluation.metrics import gold_ids, load_questions
from retriever import MODES, get_retriever

LABELS = {"bm25": "BM25 keywords only", "dense": "Embeddings only", "hybrid": "Hybrid (BM25 + embeddings, RRF)",
          "hybrid_rerank": "Hybrid + cross-encoder rerank"}


def ablate(questions, retriever, k: int = 5) -> dict:
    chunks = retriever.chunks()
    answerable = [q for q in questions if q.get("answerable", True)]
    results = {}
    for mode in MODES:
        hits, reciprocal = 0, 0.0
        for q in answerable:
            gold = gold_ids(chunks, q["expected_doc"], q["evidence"])
            if not gold:
                raise ValueError(f"Evidence {q['evidence']!r} not found in {q['expected_doc']}. Your documents changed? Rebuild the test set: python -m evaluation.make_questions")
            ids = [r["id"] for r in retriever.search(q["question"], k, mode=mode)]
            rank = next((i for i, cid in enumerate(ids, 1) if cid in gold), None)
            hits += rank is not None
            reciprocal += 1 / rank if rank else 0
        results[mode] = {"hits": hits, "total": len(answerable), "mrr": reciprocal / max(len(answerable), 1)}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="evaluation/generated_questions.jsonl")
    args = parser.parse_args()
    questions = load_questions(args.questions)
    retriever = get_retriever()
    retriever.sync()
    print(f"{'Pipeline':36}{'hit@5':16}MRR")
    for mode, r in ablate(questions, retriever).items():
        print(f"{LABELS[mode]:36}{r['hits']}/{r['total']} ({100 * r['hits'] // max(r['total'], 1)}%)".ljust(52) + f"{r['mrr']:.2f}")


if __name__ == "__main__":
    main()
