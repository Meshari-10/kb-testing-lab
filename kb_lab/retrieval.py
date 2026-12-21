"""Filter the corpus, rank with NumPy cosine similarity, then expand one link hop."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .ingest import Chunk, evidence_key
from .settings import APPROVED_STATUSES, DEFAULT_ROLE, ROLE_GRANTS, SUPPLEMENTAL_GROUPS, TOP_K


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    via: tuple[str, ...] = ()


@dataclass(frozen=True)
class Results:
    primary: list[Hit] = field(default_factory=list)
    related: list[Hit] = field(default_factory=list)
    supplemental: dict[str, list[Hit]] = field(default_factory=dict)
    elapsed: float = 0.0

    @property
    def all_hits(self):
        return [*self.primary, *self.related, *(hit for group in self.supplemental.values() for hit in group)]


def visible_to_role(chunk, role, include_drafts):
    grants = ROLE_GRANTS.get(role, ())
    status = chunk.metadata["status"].lower()
    visible_status = status in APPROVED_STATUSES or (include_drafts and status == "draft")
    return visible_status and chunk.source_path.startswith(grants)


def _matches(metadata, filters):
    for key, choices in filters.items():
        if not choices:
            continue
        values = metadata.get(key)
        values = values if isinstance(values, list) else [values]
        if not any(value in choices for value in values):
            return False
    return True


def retrieval(index, embedder, question, *, top_k=TOP_K, role=DEFAULT_ROLE, include_drafts=True, filters=None):
    started = perf_counter()
    if not question.strip() or top_k < 1:
        raise ValueError("Enter a question and choose a positive Top-K value.")

    eligible = [i for i, chunk in enumerate(index.chunks) if visible_to_role(chunk, role, include_drafts)]
    if not eligible:
        return Results(elapsed=perf_counter() - started)
    query = embedder.query(question.strip())
    # Passage and query vectors are unit length, so the dot product is cosine similarity.
    scores = index.vectors[eligible] @ query
    ordered = sorted(zip(eligible, scores), key=lambda pair: (-pair[1], pair[0]))
    hits = [Hit(index.chunks[i], float(np.clip(score, -1, 1))) for i, score in ordered]
    seen = set()

    def take(candidates, limit, *, one_per_doc=False):
        selected, docs = [], set()
        for hit in candidates:
            key = evidence_key(hit.chunk)
            if key in seen or (one_per_doc and hit.chunk.doc_id in docs):
                continue
            selected.append(hit)
            seen.add(key)
            docs.add(hit.chunk.doc_id)
            if len(selected) == limit:
                break
        return selected

    primary_candidates = [
        hit for hit in hits
        if hit.chunk.metadata.get("retrieval_group") not in SUPPLEMENTAL_GROUPS
        and _matches(hit.chunk.metadata, filters or {})
    ]
    primary = take(primary_candidates, top_k)
    supplemental = {
        key: take((hit for hit in hits if hit.chunk.metadata.get("retrieval_group") == key), 2)
        for key in SUPPLEMENTAL_GROUPS
    }

    parents = {}
    for hit in primary:
        parents.setdefault(hit.chunk.doc_id, hit.chunk.metadata.get("related_documents", []))
    # Expand the two strongest distinct matches, taking a scored section from each linked document.
    linked_from = {}
    for parent_id in list(parents)[:2]:
        for doc_id in parents[parent_id]:
            if doc_id not in parents:
                linked_from.setdefault(doc_id, []).append(parent_id)
    related = take((
        Hit(hit.chunk, hit.score, tuple(linked_from[hit.chunk.doc_id]))
        for hit in primary_candidates if hit.chunk.doc_id in linked_from
    ), 3, one_per_doc=True)

    return Results(primary, related, supplemental, perf_counter() - started)
