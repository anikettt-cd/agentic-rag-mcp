"""Scoring rules. Deterministic on purpose: no LLM judge, so scores are reproducible."""
import json
import re
from pathlib import Path

CITE = re.compile(r"\[([^\[\]]+#\d+)\]")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def cited_ids(answer: str) -> set[str]:
    return set(CITE.findall(answer or ""))


def gold_ids(chunks: dict[str, str], doc: str, evidence: str) -> set[str]:
    """Chunks of `doc` that contain the evidence phrase (found by text, so re-chunking is safe)."""
    needle = norm(evidence)
    return {cid for cid, text in chunks.items() if cid.rsplit("#", 1)[0] == doc and needle in norm(text)}


def answer_correct(answer: str, must_contain: list[str]) -> bool:
    """Every item must appear; 'a|b' inside an item accepts either spelling."""
    text = norm(answer)
    return all(any(norm(alt) in text for alt in item.split("|")) for item in must_contain)


def retrieved_ids(trace: list[dict]) -> list[str]:
    ids = []
    for step in trace:
        if step["tool"] == "search_documents":
            try:
                ids += [chunk["id"] for chunk in json.loads(step["output"])]
            except (ValueError, TypeError, KeyError):
                pass
    return ids


def score(question: dict, gold: set[str], answer: str, retrieved: list[str]) -> dict:
    if not question["answerable"]:
        return {"abstained": not cited_ids(answer)}  # should say "not in the documents" without citing
    return {
        "hit": bool(gold & set(retrieved)),
        "correct": answer_correct(answer, question["must_contain"]),
        "cited": bool(gold & cited_ids(answer)),
    }


def load_questions(path: str) -> list[dict]:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Create a test set from your uploaded documents with: python -m evaluation.make_questions")
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
