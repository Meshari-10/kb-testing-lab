"""Read Markdown evidence and split it with its source locations intact."""

import bisect
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml
from markdown_it import MarkdownIt


MARKDOWN = MarkdownIt("commonmark").enable("table")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_path: str
    headings: list[str]
    line_start: int
    line_end: int
    text: str
    metadata: dict

    @property
    def doc_id(self):
        return self.metadata["id"]

    @property
    def title(self):
        return self.metadata["title"]

    @property
    def embedding_text(self):
        heading = " > ".join(dict.fromkeys([self.title, *self.headings]))
        return f"{heading}\n\n{self.text}"


def read_corpus(source_root: Path) -> dict[str, bytes]:
    kb_dir = source_root / "knowledge-base"
    if not kb_dir.is_dir() or kb_dir.is_symlink() or kb_dir.resolve() != kb_dir.absolute():
        raise ValueError(f"Expected a local knowledge-base directory at {kb_dir}")
    sources = {}
    for path in sorted(kb_dir.rglob("*")):
        if path.suffix.lower() == ".md" and path.is_file():
            if path.is_symlink() or path.resolve() != path.absolute():
                raise ValueError(f"Linked Markdown is outside the ingestion contract: {path}")
            sources[path.relative_to(source_root).as_posix()] = path.read_bytes()
    return sources


def corpus_fingerprint(sources: dict[str, bytes]) -> str:
    entries = [(path, hashlib.sha256(raw).hexdigest()) for path, raw in sources.items()]
    return hashlib.sha256(json.dumps(sorted(entries)).encode()).hexdigest()


def _parse_document(raw: bytes):
    lines = raw.decode("utf-8-sig").splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("Missing YAML frontmatter")
    end = next((i for i, line in enumerate(lines[1:], 1) if line.strip() in {"---", "..."}), None)
    if end is None:
        raise ValueError("Unclosed YAML frontmatter")

    def yaml_date(value):
        if isinstance(value, date):
            return value.isoformat()
        raise TypeError(f"Unsupported YAML value: {type(value).__name__}")

    metadata = yaml.safe_load("".join(lines[1:end]))
    if not isinstance(metadata, dict):
        raise ValueError("Frontmatter must be a mapping")
    for key in ("id", "title", "owner_team", "domain", "type", "status"):
        value = metadata.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Metadata field {key!r} must be a nonempty string")
    for key in ("tools", "related_documents"):
        values = metadata.get(key, [])
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError(f"Metadata field {key!r} must be a list of strings")
    if "retrieval_group" in metadata and not isinstance(metadata["retrieval_group"], str):
        raise ValueError("Metadata field 'retrieval_group' must be a string")
    metadata = json.loads(json.dumps(metadata, default=yaml_date, allow_nan=False))
    return metadata, "".join(lines[end + 1:]), end + 1


def _sections(body):
    """Use Markdown's heading tree and block maps, including setext headings."""
    tokens = MARKDOWN.parse(body)
    lines = body.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    stack = []
    boundaries = []
    start = 0
    for i, token in enumerate(tokens):
        if token.level != 0 or not token.map or token.nesting < 0:
            continue
        first, last = token.map
        if token.type == "heading_open":
            yield [title for _, title in stack], start, offsets[first], boundaries, offsets
            level = int(token.tag[1:])
            stack = [(depth, title) for depth, title in stack if depth < level]
            stack.append((level, tokens[i + 1].content.strip()))
            start, boundaries = offsets[last], []
        else:
            boundaries.append(offsets[last])
    yield [title for _, title in stack], start, len(body), boundaries, offsets


def _split_section(body, start, end, block_ends, fits):
    """Prefer complete blocks, then line or word boundaries for oversized blocks."""
    block_ends = sorted({*block_ends, end})
    while start < end:
        remaining = body[start:end]
        if not remaining.strip():
            break
        best = start
        for boundary in block_ends[bisect.bisect_right(block_ends, start):]:
            if not fits(body[start:boundary].strip()):
                break
            best = boundary
        if best == start:
            low, high = start + 1, end
            while low <= high:
                midpoint = (low + high) // 2
                if fits(body[start:midpoint].strip()):
                    best, low = midpoint, midpoint + 1
                else:
                    high = midpoint - 1
            if best == start:
                raise ValueError("Chunk title and headings leave no room for evidence")
            for separator in ("\n", " ", "\t"):
                preferred = body.rfind(separator, start + (best - start) // 2, best)
                if preferred >= start and body[start:preferred].strip():
                    if fits(body[start:preferred].strip()):
                        best = preferred + 1
                        break

        raw = body[start:best]
        first = start + len(raw) - len(raw.lstrip())
        stop = start + len(raw.rstrip())
        if first < stop:
            yield first, stop
        start = best


def make_chunks(sources, embedder):
    chunks = []
    seen_ids = set()
    for path, raw in sources.items():
        try:
            metadata, body, frontmatter_lines = _parse_document(raw)
            doc_id = metadata["id"]
            if doc_id in seen_ids:
                raise ValueError(f"Duplicate document ID {doc_id!r}")
            seen_ids.add(doc_id)
            start_count = len(chunks)
            for headings, start, end, block_ends, offsets in _sections(body):
                title_path = " > ".join(dict.fromkeys([metadata["title"], *headings]))

                def fits(text):
                    return embedder.passage_fits(f"{title_path}\n\n{text}")

                for first, stop in _split_section(body, start, end, block_ends, fits):
                    line_start = frontmatter_lines + bisect.bisect_right(offsets, first)
                    line_end = frontmatter_lines + bisect.bisect_right(offsets, stop - 1)
                    text = body[first:stop]
                    identity = json.dumps([doc_id, path, first, stop, text])
                    chunk_id = f"{doc_id}:{hashlib.sha256(identity.encode()).hexdigest()}"
                    chunks.append(Chunk(chunk_id, path, headings, line_start, line_end, text, metadata))
            if len(chunks) == start_count:
                raise ValueError("Markdown contains no body evidence")
        except (ValueError, TypeError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return chunks


def evidence_key(chunk):
    return re.sub(r"\s+", " ", chunk.text).strip()
