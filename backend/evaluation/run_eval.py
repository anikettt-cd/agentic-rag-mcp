"""Compare a single-search baseline with the agent.  Run: python -m evaluation.run_eval"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import llm
from evaluation.metrics import gold_ids, load_questions, retrieved_ids, score
from mcp_client import run_agent
from retriever import get_retriever

BASELINE_PROMPT = (
    "Answer using only the passages. Cite passage ids like [file.md#0]. "
    "If the passages do not contain the answer, say it is not in the documents and cite nothing."
)


async def evaluate(questions, chunks, agent_fn, baseline_fn) -> list[dict]:
    rows = []
    for number, q in enumerate(questions, 1):
        q.setdefault("answerable", True)
        gold = set()
        if q["answerable"]:
            gold = gold_ids(chunks, q["expected_doc"], q["evidence"])
            if not gold:
                raise ValueError(f"Question {number}: evidence {q['evidence']!r} not found in {q['expected_doc']}. Your documents changed? Rebuild the test set: python -m evaluation.make_questions")
        row = {"question": q["question"], "answerable": q["answerable"]}
        for name in ("baseline", "agent"):
            started = time.perf_counter()
            try:
                out = baseline_fn(q["question"]) if name == "baseline" else await agent_fn(q["question"])
                trace = out.get("trace", [])
                retrieved = out.get("retrieved") or retrieved_ids(trace)
                answer, error = out["answer"] or "", None
            except Exception as exc:  # a rate limit must not look like a wrong answer
                trace, retrieved, answer, error = [], [], "", str(exc)
            row[name] = {**score(q, gold, answer, retrieved), "answer": answer, "error": error,
                         "steps": len(trace), "seconds": round(time.perf_counter() - started, 1)}
        print(f"  {number}/{len(questions)} done")
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> str:
    answerable = [r for r in rows if r["answerable"]]
    other = [r for r in rows if not r["answerable"]]

    def rate(system, key, subset):
        if not subset:
            return "n/a"
        hits = sum(bool(r[system][key]) for r in subset)
        return f"{hits}/{len(subset)} ({100 * hits // len(subset)}%)"

    def mean(system, key):
        return f"{sum(r[system][key] for r in rows) / len(rows):.1f}"

    lines = [f"{'':26}{'Single search':18}{'Agent'}"]
    for label, key, subset in [("Retrieval hit@5", "hit", answerable), ("Answer accuracy", "correct", answerable),
                               ("Citation accuracy", "cited", answerable), ("Abstains correctly", "abstained", other)]:
        lines.append(f"{label:26}{rate('baseline', key, subset):18}{rate('agent', key, subset)}")
    lines.append(f"{'Avg steps / seconds':26}{mean('baseline', 'steps') + ' / ' + mean('baseline', 'seconds'):18}"
                 f"{mean('agent', 'steps')} / {mean('agent', 'seconds')}")
    for system in ("baseline", "agent"):
        failed = sum(bool(r[system]["error"]) for r in rows)
        if failed:
            lines.append(f"WARNING: {failed} {system} calls errored and count as misses. Rerun before quoting results.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="evaluation/generated_questions.jsonl")
    parser.add_argument("--out", default="evaluation/results.json")
    args = parser.parse_args()
    questions = load_questions(args.questions)
    retriever = get_retriever()
    retriever.sync()

    def baseline(question: str) -> dict:
        top = retriever.search(question, 5)  # the same pipeline as the agent, but one search and one answer
        passages = "\n\n".join(f"[{c['id']}] {c['text']}" for c in top)
        reply = llm.client().chat.completions.create(model=llm.model(), messages=[
            {"role": "system", "content": BASELINE_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{passages}"}])
        return {"answer": reply.choices[0].message.content, "retrieved": [c["id"] for c in top]}

    rows = asyncio.run(evaluate(questions, retriever.chunks(), run_agent, baseline))
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print("\n" + summarize(rows) + f"\n\nPer-question answers saved to {args.out}")


if __name__ == "__main__":
    main()
