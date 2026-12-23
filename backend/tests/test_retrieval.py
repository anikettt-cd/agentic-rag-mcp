from chunker import chunk_document, split_sections
from retriever import MODES, get_retriever, rrf

DOC = """# Network Setup
Connect the gateway to power and wait for the green light.

## Pairing
Hold the pair button for five seconds to pair a sensor.

2.1 Security Settings
Rotate the device key every ninety days.

1. Install the app
2. Sign in
"""


def test_chunks_follow_sections_and_keep_titles():
    sections = dict(split_sections(DOC))
    assert {"Network Setup", "Pairing", "2.1 Security Settings"} <= set(sections)
    assert "Install the app" in sections["2.1 Security Settings"]  # numbered steps are not headings
    assert "Guide > Setup" in dict(split_sections("# Guide\n## Setup\nPlug it in."))  # stacked headings keep hierarchy
    assert all(c.section for c in chunk_document(DOC))


def test_long_sections_are_split_with_overlap():
    chunks = chunk_document("# Big\n" + " ".join(f"w{i}" for i in range(400)))
    assert len(chunks) > 2 and all(c.section == "Big" for c in chunks)
    assert set(chunks[0].text.split()[-30:]) & set(chunks[1].text.split())


def test_rrf_rewards_agreement():
    fused = dict(rrf([[1, 2, 3], [3, 1, 4]]))
    assert fused[1] > fused[2] and fused[3] > fused[4]
    assert abs(fused[1] - (1 / 61 + 1 / 62)) < 1e-9


def test_every_mode_returns_results_and_scope_holds(tmp_path, monkeypatch):
    (tmp_path / "gate.md").write_text(DOC)
    (tmp_path / "other.md").write_text("# Billing\nInvoices are sent monthly.")
    monkeypatch.setenv("DOCS_DIR", str(tmp_path))
    r = get_retriever()
    r.sync()
    for mode in MODES:
        top = r.search("how do I pair a sensor", 3, mode=mode)
        assert top and top[0]["id"].startswith("gate.md"), mode
        assert top[0]["section"]
    assert r.search("invoices", 3, only=["gate.md"], mode="bm25") == []
    assert r.search("invoices", 3, only=[]) == []


def test_sync_is_incremental_and_follows_file_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_DIR", str(tmp_path))
    (tmp_path / "a.md").write_text("# A\nalpha topic")
    r = get_retriever()
    r.sync()
    version = r.store.version()
    r.sync()
    assert r.store.version() == version  # nothing changed, nothing re-embedded
    (tmp_path / "a.md").write_text("# A\nbeta topic")
    r.sync()
    assert "beta" in r.search("beta", 1)[0]["text"]
    (tmp_path / "a.md").unlink()
    r.sync()
    assert r.search("beta", 1) == []
