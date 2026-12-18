from evaluation import make_questions as mq

TEXT_A = "The gateway publishes telemetry over MQTT on port 8883 every thirty seconds to the broker. " * 4
TEXT_B = "Firmware updates are signed and rolled out to one percent of devices before the full fleet. " * 4
CHUNKS = {"a.md#0": TEXT_A, "b.md#0": TEXT_B, "b.md#1": "tiny", "a.md#1": TEXT_A + " extra"}


def fake_ask(system, user):
    if system == mq.UNANSWERABLE:
        return {"question": "Who founded the company?"}
    if "MQTT" in user:
        return {"question": "How often is data sent?", "evidence": "over MQTT on port 8883", "must_contain": ["thirty seconds"]}
    return {"question": "How are updates released?", "evidence": "text that is not in the passage", "must_contain": ["x"]}


def test_valid_requires_evidence_and_facts_in_passage():
    good = {"question": "q?", "evidence": "MQTT on port 8883", "must_contain": ["thirty seconds"]}
    assert mq.valid(good, TEXT_A)
    assert not mq.valid({**good, "evidence": "invented phrase"}, TEXT_A)
    assert not mq.valid({**good, "must_contain": ["forty seconds"]}, TEXT_A)
    assert not mq.valid({"question": "q?"}, TEXT_A)


def test_pick_spreads_documents_and_skips_short_passages():
    picked = mq.pick(CHUNKS, 2)
    assert {cid.split("#")[0] for cid in picked} == {"a.md", "b.md"} and "b.md#1" not in picked


def test_generate_drops_bad_questions_and_dedupes():
    questions = mq.generate(CHUNKS, count=5, unanswerable=1, ask=fake_ask)
    answerable = [q for q in questions if q.get("answerable", True)]
    assert [q["expected_doc"] for q in answerable] == ["a.md"]  # the b.md question had invented evidence
    assert answerable[0]["must_contain"] == ["thirty seconds"]
    assert sum(not q.get("answerable", True) for q in questions) == 1


def test_generate_survives_model_errors():
    def broken(system, user):
        raise RuntimeError("rate limited")

    assert mq.generate(CHUNKS, ask=broken) == []
