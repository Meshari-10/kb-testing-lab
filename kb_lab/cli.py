"""Set up the local model, rebuild the index, or run independent smoke tests."""

import argparse
import json
import sys

from .embeddings import E5, download_model
from .index import current_fingerprint, load_index, rebuild_index
from .ingest import evidence_key
from .ollama import build_context, generate, local_models
from .retrieval import retrieval
from .scenarios import SCENARIOS
from .settings import DEMO_ROOT, OLLAMA_MODEL, SOURCE_ROOT, TOP_K


def _rank(hits, expected):
    if expected is None:
        return None
    doc_id, heading = expected
    return next((i for i, hit in enumerate(hits, 1)
                 if hit.chunk.doc_id == doc_id and heading in hit.chunk.headings), 0)


def evaluate(index, embedder, top_k):
    rows = []
    for scenario in SCENARIOS:
        for language in ("en", "ar"):
            question = getattr(scenario, language)
            result = retrieval(index, embedder, question, top_k=top_k)
            primary_rank = _rank(result.primary, scenario.primary)
            supplemental_rank = _rank(
                [hit for group in result.supplemental.values() for hit in group], scenario.supplemental
            )
            unique = len({evidence_key(hit.chunk) for hit in result.all_hits}) == len(result.all_hits)
            rows.append({
                "scenario": scenario.key, "language": language, "question": question,
                "primary_rank": primary_rank, "supplemental_rank": supplemental_rank,
                "retrieval_ms": round(result.elapsed * 1000, 1),
                "primary": [[hit.chunk.doc_id, hit.chunk.headings[-1] if hit.chunk.headings else "", round(hit.score, 4)]
                            for hit in result.primary],
                "related": [hit.chunk.doc_id for hit in result.related],
                "supplemental": {name: [hit.chunk.headings for hit in hits]
                                 for name, hits in result.supplemental.items()},
                "passed": primary_rank != 0 and supplemental_rank != 0 and unique,
            })

    question = SCENARIOS[0].en
    shared = retrieval(index, embedder, question, role="Shared reader")
    without_drafts = retrieval(index, embedder, question, include_drafts=False)
    filtered = retrieval(index, embedder, question, filters={"domain": {"paper-craft"}, "tools": {"ruler"}})
    linked = retrieval(index, embedder, question, top_k=1)
    integrity = {
        "shared_role_restricted_to_shared_paths": bool(shared.all_hits) and all(
            hit.chunk.source_path.startswith("knowledge-base/shared/") for hit in shared.all_hits
        ),
        "draft_exclusion_all_result_groups": all(hit.chunk.metadata["status"] != "draft" for hit in without_drafts.all_hits),
        "combined_metadata_filters": bool(filtered.primary) and all(
            hit.chunk.metadata["domain"] == "paper-craft" and "ruler" in hit.chunk.metadata["tools"]
            for hit in filtered.primary + filtered.related
        ),
        "filtered_query_keeps_supplemental_groups": all(filtered.supplemental.values()),
        "related_expansion_observed": bool(linked.related),
    }
    report = {
        "top_k": top_k, "documents": len({chunk.doc_id for chunk in index.chunks}),
        "chunks": len(index.chunks), "dimension": index.vectors.shape[1],
        "passed": sum(row["passed"] for row in rows), "total": len(rows),
        "integrity": integrity, "cases": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] == report["total"] and all(integrity.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare-model", help="Download the pinned E5 model using the network")
    commands.add_parser("rebuild", help="Build the local vector index from Markdown")
    commands.add_parser("models", help="List visible local Ollama models")
    evaluate_args = commands.add_parser("evaluate", help="Run all bilingual retrieval tests without Ollama")
    evaluate_args.add_argument("--top-k", type=int, default=TOP_K)
    ask_args = commands.add_parser("ask", help="Run one real end-to-end Ollama test")
    ask_args.add_argument("scenario", choices=[scenario.key for scenario in SCENARIOS])
    ask_args.add_argument("--language", choices=("en", "ar"), default="en")
    ask_args.add_argument("--model", default=OLLAMA_MODEL)
    args = parser.parse_args()

    if args.command == "models":
        print(json.dumps(local_models()))
        return 0
    if args.command == "prepare-model":
        download_model()
        return 0
    if args.command in {"evaluate", "ask"} and SOURCE_ROOT != DEMO_ROOT:
        raise ValueError("The canned test scenarios use the demo corpus. Unset KB_SOURCE_ROOT to run them.")
    embedder = E5()
    if args.command == "rebuild":
        index = rebuild_index(embedder)
        print(f"Indexed {len(index.chunks)} chunks with {index.vectors.shape[1]} dimensions.")
        return 0

    index = load_index()
    if index is None or index.fingerprint != current_fingerprint():
        raise ValueError("The index is missing or out of date. Run python -m kb_lab.cli rebuild.")
    if args.command == "evaluate":
        return evaluate(index, embedder, args.top_k)

    scenario = next(scenario for scenario in SCENARIOS if scenario.key == args.scenario)
    question = getattr(scenario, args.language)
    result = retrieval(index, embedder, question)
    context = build_context(result)
    answer = generate(args.model, question, context)
    print(json.dumps({
        "scenario": scenario.key, "language": args.language, "question": question,
        "review_criteria": scenario.review, "model": args.model, "status": answer.status, "answer": answer.text,
        "retrieval_ms": round(result.elapsed * 1000, 1), "generation_ms": round(answer.elapsed * 1000, 1),
        "prompt_tokens": answer.prompt_tokens, "generated_tokens": answer.generated_tokens,
        "sources": {label: {"path": hit.chunk.source_path, "title": hit.chunk.title,
                            "headings": hit.chunk.headings, "line_start": hit.chunk.line_start,
                            "line_end": hit.chunk.line_end} for label, hit in answer.sources.items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError) as error:
        print(f"Lab error: {error}", file=sys.stderr)
        sys.exit(1)
