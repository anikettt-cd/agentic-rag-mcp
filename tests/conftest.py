import pytest

LEAVE = """# Leave Policy
Every full-time employee receives 12 days of casual leave and 10 days of sick leave per calendar year.
Casual leave must be requested two working days in advance. Sick leave longer than three days needs a medical certificate.
Unused casual leave lapses on 31 December. Up to 5 days of earned leave can be carried forward.
"""
REMOTE = """# Remote Work Policy
Employees may work remotely up to two days per week with manager approval.
New joiners must work from the office for their first three months.
All remote access to company systems requires the VPN and multi-factor authentication.
"""


@pytest.fixture(autouse=True)
def offline_backends(monkeypatch, tmp_path_factory):
    """Tests are self-contained: their own documents, their own index, built-in stand-in models.
    Nothing here reads your real docs/ folder or data/index.db, and no API key is needed."""
    docs = tmp_path_factory.mktemp("docs")
    (docs / "leave_policy.md").write_text(LEAVE)
    (docs / "remote_work.md").write_text(REMOTE)
    monkeypatch.setenv("DOCS_DIR", str(docs))
    monkeypatch.setenv("EMBED_MODEL", "hash")
    monkeypatch.setenv("RERANK_MODEL", "overlap")
    monkeypatch.setenv("INDEX_DB", str(tmp_path_factory.mktemp("index") / "index.db"))
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
