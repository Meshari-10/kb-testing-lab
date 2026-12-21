"""Load the pinned local E5 snapshot and apply its asymmetric prefixes."""

import os
from threading import Lock

from .settings import E5_DIR, E5_REPO, E5_REVISION, E5_TOKEN_BUDGET


def download_model():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=E5_REPO,
        revision=E5_REVISION,
        local_dir=E5_DIR,
        allow_patterns=["*.json", "tokenizer*", "sentencepiece.bpe.model", "model.safetensors"],
        ignore_patterns=["onnx/*", "openvino/*"],
    )
    (E5_DIR / ".kb-revision").write_text(E5_REVISION, encoding="ascii")


class E5:
    def __init__(self):
        revision_file = E5_DIR / ".kb-revision"
        if not revision_file.is_file() or revision_file.read_text(encoding="ascii") != E5_REVISION:
            raise ValueError("Local E5 snapshot is missing. Run python -m kb_lab.cli prepare-model.")

        import torch
        from sentence_transformers import SentenceTransformer

        # The small index and single queries do not benefit from using every CPU thread.
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.model = SentenceTransformer(str(E5_DIR), device="cpu", local_files_only=True)
        self.dimension = self.model.get_embedding_dimension()
        self.limit = min(E5_TOKEN_BUDGET, self.model.max_seq_length)
        self.lock = Lock()

    def passage_fits(self, text):
        with self.lock:
            ids = self.model.tokenizer.encode(f"passage: {text}", truncation=False, verbose=False)
        return len(ids) <= self.limit

    def passages(self, texts):
        with self.lock:
            return self.model.encode(
                [f"passage: {text}" for text in texts], normalize_embeddings=True,
                show_progress_bar=False, batch_size=16,
            )

    def query(self, text):
        formatted = f"query: {text}"
        with self.lock:
            ids = self.model.tokenizer.encode(formatted, truncation=False, verbose=False)
            if len(ids) > self.model.max_seq_length:
                raise ValueError(f"Question exceeds E5's {self.model.max_seq_length}-token input limit.")
            return self.model.encode(formatted, normalize_embeddings=True, show_progress_bar=False)
