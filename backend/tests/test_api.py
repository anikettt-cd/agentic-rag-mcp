from fastapi.testclient import TestClient

import io

from docx import Document

import api
from retriever import get_retriever

PDF = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
       b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 100]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
       b"4 0 obj<</Length 44>>stream\nBT /F1 12 Tf 10 50 Td (Parking permits cost 500 rupees) Tj ET\nendstream endobj\n"
       b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\ntrailer<</Root 1 0 R/Size 6>>\nstartxref\n0\n%%EOF")


def make_client(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCS_DIR", str(tmp_path))
    return TestClient(api.app)


def test_upload_pdf_list_search_delete(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    reply = client.post("/documents", files={"file": ("parking.pdf", PDF)})
    assert reply.status_code == 201 and reply.json() == {"name": "parking.pdf.txt", "chunks": 1}
    assert client.get("/documents").json()[0]["name"] == "parking.pdf.txt"
    assert get_retriever().search("parking permits")[0]["id"] == "parking.pdf.txt#0"
    assert client.delete("/documents/parking.pdf.txt").status_code == 204
    assert client.get("/documents").json() == []


def test_upload_rejects_bad_files(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    assert client.post("/documents", files={"file": ("x.exe", b"hi")}).status_code == 415
    assert client.post("/documents", files={"file": ("empty.txt", b"  ")}).status_code == 422
    assert client.post("/documents", files={"file": ("broken.pdf", b"not a pdf")}).status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_upload_filename_cannot_escape_folder(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path / "docs")
    client.post("/documents", files={"file": ("../../evil.txt", b"hello")})
    assert [p.name for p in (tmp_path / "docs").iterdir()] == ["evil.txt"]
    assert client.delete("/documents/..%2F..%2Fetc").status_code == 404


def test_upload_docx(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    buffer = io.BytesIO()
    doc = Document()
    doc.add_paragraph("The office closes at 6 pm.")
    doc.save(buffer)
    assert client.post("/documents", files={"file": ("hours.docx", buffer.getvalue())}).status_code == 201
    assert "6 pm" in (tmp_path / "hours.docx.txt").read_text()
