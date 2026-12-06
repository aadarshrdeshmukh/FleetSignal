"""Validate chunk boundaries, real offline vector search and snapshot refresh."""
import pytest

from rag.ingest import chunk_document, ingest
from rag.retriever import retrieve


def test_chunk_boundaries_and_headings():
    text = "# Disk\n## Symptoms\nLog volume fills.\n## Fix\nRotate logs."
    fixed = chunk_document("disk.md", text, chunk_size=30, overlap=5)
    assert len(fixed) == 3
    assert [c.section for c in chunk_document("disk.md", text, "semantic")] == ["Symptoms", "Fix"]
    with pytest.raises(ValueError):
        chunk_document("disk.md", text, chunk_size=20, overlap=20)


def test_offline_retrieval_and_snapshot_refresh(tmp_path):
    docs, db = tmp_path / "runbooks", tmp_path / "db"
    docs.mkdir()
    documents = {
        "heap.md": "Heap growth after garbage collection indicates memory leakage in a JVM.",
        "disk.md": "Rotate retained logs and reclaim disk space on the filesystem.",
        "network.md": "Saturated inbound network traffic produces packet drops.",
        "tls.md": "An expired TLS certificate breaks the client handshake. Renew the certificate.",
    }
    for name, text in documents.items():
        (docs / name).write_text(text)
    assert ingest(docs, db) == 4
    assert ingest(docs, db) == 4
    q = "How can I renew an expired TLS certificate causing handshake failures?"
    assert retrieve(q, db_dir=db)[0]["source"] == "tls.md"
    assert "tls.md" in {c["source"] for c in retrieve(q, mmr=True, db_dir=db)}
    (docs / "tls.md").unlink()
    assert ingest(docs, db) == 3
    assert "tls.md" not in {c["source"] for c in retrieve(q, db_dir=db)}
