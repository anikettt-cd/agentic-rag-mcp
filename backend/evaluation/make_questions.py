"""Build a test set from whatever documents are indexed (the ones uploaded in the UI).
Run: python -m evaluation.make_questions   (needs the LLM key in .env)"""
import argparse
import json
import random
from pathlib import Path

import llm
from evaluation.metrics import norm
from retriever import get_retriever

ANSWERABLE = (
    "You write test questions for a document search system. From the passage, write ONE question that a user "
    "who has not seen it might ask and that the passage answers. Paraphrase: do not reuse the passage's distinctive "
    'wording in the question. Format: {"question": str, "evidence": str, "must_contain": [str]}. '
    '"evidence" is a 4 to 10 word phrase copied exactly from the passage that holds the answer. '
    '"must_contain" has 1 or 2 short key facts (a number, name or term) copied exactly from the passage '
    "that a correct answer must include."
)
UNANSWERABLE = (
    "Write ONE plausible question on the same general subject as the passage that the passage does NOT answer. "
    'Format: {"question": str}.'
)


def valid(item: dict, text: str) -> bool:
    """Keep a generated question only if its evidence and key facts really appear in the passage."""
    haystack = norm(text)
    facts = item.get("must_contain")
    facts = [f for f in facts if isinstance(f, str) and f.strip()] if isinstance(facts, list) else []
    evidence = norm(item.get("evidence") if isinstance(item.get("evidence"), str) else "")
    question = item.get("question") if isinstance(item.get("question"), str) else ""
    return bool(question.strip() and evidence and evidence in haystack and facts and all(norm(f) in haystack for f in facts))


def pick(chunks: dict[str, str], count: int, seed: int = 7) -> list[str]:
    """Spread the sample across documents; skip passages too short to hold a fact."""
    by_doc: dict[str, list[str]] = {}
    for cid, text in chunks.items():
        if len(text.split()) >= 40:
            by_doc.setdefault(cid.rsplit("#", 1)[0], []).append(cid)
    rng = random.Random(seed)
    for ids in by_doc.values():
        rng.shuffle(ids)
    picked: list[str] = []
    while len(picked) < count and any(by_doc.values()):
        for ids in by_doc.values():
            if ids and len(picked) < count:
                picked.append(ids.pop())
    return picked


def generate(chunks: dict[str, str], count: int = 20, unanswerable: int = 3, ask=None) -> list[dict]:
    ask = ask or llm.ask_json
    candidates = pick(chunks, count * 2 + unanswerable)
    questions, seen = [], set()
    for cid in candidates:
        if len(questions) >= count:
            break
        try:
            item = ask(ANSWERABLE, f"Passage:\n{chunks[cid]}")
        except Exception:
            continue  # one bad model reply should not stop the run
        if valid(item, chunks[cid]) and norm(item["question"]) not in seen:
            seen.add(norm(item["question"]))
            questions.append({"question": item["question"].strip(), "expected_doc": cid.rsplit("#", 1)[0],
                              "evidence": item["evidence"].strip(), "must_contain": item["must_contain"]})
    for cid in [c for c in candidates if c not in {q["expected_doc"] for q in questions}][:unanswerable]:
        try:
            item = ask(UNANSWERABLE, f"Passage:\n{chunks[cid]}")
        except Exception:
            continue
        if isinstance(item.get("question"), str) and norm(item["question"]) not in seen:
            seen.add(norm(item["question"]))
            questions.append({"question": item["question"].strip(), "answerable": False})
    return questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--unanswerable", type=int, default=3)
    parser.add_argument("--out", default="evaluation/generated_questions.jsonl")
    args = parser.parse_args()
    retriever = get_retriever()
    retriever.sync()
    chunks = retriever.chunks()
    if not chunks:
        raise SystemExit("No documents are indexed. Upload documents in the web UI (or put files in docs/) first.")
    questions = generate(chunks, args.count, args.unanswerable)
    Path(args.out).write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n")
    answerable = sum(q.get("answerable", True) for q in questions)
    print(f"Wrote {answerable} answerable and {len(questions) - answerable} unanswerable questions to {args.out}")
    print("Skim the file. Remove a question only if it is wrong or unclear, never to raise a score.")
    print("For the unanswerable ones, check that your documents really do not answer them.")


if __name__ == "__main__":
    main()
