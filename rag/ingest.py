"""Build a versioned local MiniLM index from the Markdown runbook corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import DATA_DIR, OUTPUT_DIR, configure_logging

RUNBOOKS_DIR = DATA_DIR / "runbooks"
DB_DIR = OUTPUT_DIR / "chroma"
MODEL_DIR = DATA_DIR / "models" / "all-MiniLM-L6-v2"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    """Text and auditable Markdown location for one indexed passage."""

    source: str
    section: str
    text: str


def chunk_document(source: str, text: str, strategy: str = "fixed",
                   chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Split by character window or Markdown section, preserving source metadata."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    if strategy not in {"fixed", "semantic"}:
        raise ValueError("Use fixed or semantic chunking")
    headings = [(m.start(), m.group(1).strip()) for m in
                re.finditer(r"^#{1,6}[ \t]+(.+)$", text, flags=re.MULTILINE)]
    if not headings or headings[0][0] > 0:
        headings.insert(0, (0, Path(source).stem))
    chunks: list[Chunk] = []
    if strategy == "semantic":
        for index, (start, section) in enumerate(headings):
            end = headings[index + 1][0] if index + 1 < len(headings) else len(text)
            passage = text[start:end].strip()
            if passage and not re.fullmatch(r"#{1,6}\s+[^\n]+", passage):
                chunks.append(Chunk(source, section, passage))
        return chunks
    for start in range(0, len(text), chunk_size - overlap):
        section = next(title for offset, title in reversed(headings) if offset <= start)
        passage = text[start:start + chunk_size].strip()
        if passage:
            chunks.append(Chunk(source, section, passage))
        if start + chunk_size >= len(text):
            break
    return chunks


@lru_cache(maxsize=1)
def encoder() -> SentenceTransformer:
    """Load the bundled encoder once per process, without network access."""
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(f"Bundled MiniLM weights missing at {MODEL_DIR}")
    return SentenceTransformer(str(MODEL_DIR), device="cpu", local_files_only=True)


def embed(texts: list[str]) -> np.ndarray:
    """Return unit-length embeddings so dot products are cosine similarities."""
    return encoder().encode(texts, batch_size=32, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)


def database(directory: Path) -> chromadb.ClientAPI:
    """Open a persistent, telemetry-disabled local Chroma database."""
    return chromadb.PersistentClient(path=str(directory),
                                    settings=Settings(anonymized_telemetry=False))


def active_collection(directory: Path = DB_DIR) -> chromadb.Collection:
    """Open the last completely built snapshot."""
    manifest = Path(directory) / "active.json"
    if not manifest.is_file():
        raise FileNotFoundError("Run python -m rag.ingest to create the runbook index")
    snapshot = json.loads(manifest.read_text())["collection"]
    return database(Path(directory)).get_collection(snapshot, embedding_function=None)


def ingest(runbooks_dir: Path = RUNBOOKS_DIR, db_dir: Path = DB_DIR, strategy: str = "fixed",
           chunk_size: int = 500, overlap: int = 80) -> int:
    """Index the current corpus; publish its manifest only after every vector is saved."""
    chunks = [chunk for path in sorted(Path(runbooks_dir).glob("*.md"))
              for chunk in chunk_document(path.name, path.read_text(encoding="utf-8"),
                                          strategy, chunk_size, overlap)]
    if not chunks:
        raise ValueError("No runbook content found")
    db_dir = Path(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    # Include the embedding input format in the fingerprint when changing it.
    digest = hashlib.sha256(b"minilm-1110a243-source-section-text-v1")
    for chunk in chunks:
        digest.update(json.dumps(asdict(chunk), sort_keys=True).encode())
    name = "runbooks-" + digest.hexdigest()[:24]
    collection = database(db_dir).get_or_create_collection(
        name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
    )
    if collection.count() != len(chunks):
        for start in range(0, len(chunks), 128):
            batch = chunks[start:start + 128]
            inputs = [f"{Path(c.source).stem.replace('-', ' ')} — {c.section}\n{c.text}" for c in batch]
            collection.upsert(ids=[str(start + i) for i in range(len(batch))],
                              embeddings=embed(inputs).tolist(), documents=[c.text for c in batch],
                              metadatas=[{"source": c.source, "section": c.section} for c in batch])
    if collection.count() != len(chunks):
        raise RuntimeError("Runbook snapshot is incomplete")
    with tempfile.NamedTemporaryFile(mode="w", dir=db_dir, delete=False) as handle:
        json.dump({"collection": name, "strategy": strategy, "chunks": len(chunks)}, handle)
    Path(handle.name).replace(db_dir / "active.json")
    return len(chunks)


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["fixed", "semantic"], default="fixed")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=80)
    args = parser.parse_args()
    LOGGER.info("Indexed %d chunks in %s", ingest(strategy=args.strategy, chunk_size=args.chunk_size,
                                                  overlap=args.overlap), DB_DIR)
