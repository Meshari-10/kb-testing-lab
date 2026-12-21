"""A single atomic snapshot keeps the vectors and evidence in the same order."""

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from zipfile import BadZipFile

import numpy as np

from .ingest import Chunk, corpus_fingerprint, make_chunks, read_corpus
from .settings import E5_REPO, E5_REVISION, E5_TOKEN_BUDGET, INDEX_PATH, SOURCE_ROOT


FORMAT = {"version": 1, "model": E5_REPO, "revision": E5_REVISION, "token_budget": E5_TOKEN_BUDGET}


@dataclass(frozen=True)
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray
    fingerprint: str


def load_index(path=INDEX_PATH):
    try:
        with np.load(path, allow_pickle=False) as snapshot:
            manifest = json.loads(snapshot["manifest"].item())
            vectors = snapshot["vectors"]
        if manifest["format"] != FORMAT:
            raise ValueError("Index format or embedding configuration changed")
        chunks = [Chunk(**record) for record in manifest["chunks"]]
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError("Vector and chunk counts do not match")
        return Index(chunks, vectors, manifest["fingerprint"])
    except FileNotFoundError:
        return None
    except (ValueError, TypeError, KeyError, OSError, BadZipFile) as exc:
        raise ValueError(f"Cannot load the index. Rebuild it. {exc}") from exc


def rebuild_index(embedder, source_root=SOURCE_ROOT, path=INDEX_PATH):
    sources = read_corpus(source_root)
    fingerprint = corpus_fingerprint(sources)
    chunks = make_chunks(sources, embedder)
    vectors = (
        np.asarray(embedder.passages([chunk.embedding_text for chunk in chunks]), dtype=np.float32)
        if chunks else np.empty((0, embedder.dimension), dtype=np.float32)
    )
    if vectors.shape != (len(chunks), embedder.dimension) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding matrix")
    if len(chunks) and not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Index expected normalized embeddings")

    manifest = {"format": FORMAT, "fingerprint": fingerprint, "chunks": [asdict(c) for c in chunks]}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
            temp_path = temp.name
            np.savez_compressed(temp, vectors=vectors, manifest=json.dumps(manifest, ensure_ascii=False))
        if corpus_fingerprint(read_corpus(source_root)) != fingerprint:
            raise ValueError("Knowledge files changed during the build. Run the rebuild again.")
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
    return Index(chunks, vectors, fingerprint)


def current_fingerprint():
    return corpus_fingerprint(read_corpus(SOURCE_ROOT))
