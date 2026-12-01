"""Compare retrieval pipelines on the sample paper. No API key needed.

    python -m eval.run_eval
"""

import json
import statistics
import time
from pathlib import Path

from docchat import retrieval
from docchat.loader import load_pdf
from eval.metrics import first_relevant_rank, hit_rate, is_relevant, mrr, sign_test

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "2604.24835v1.pdf"
EVAL = ROOT / "eval"
DEPTH = 10

# label -> (search mode, use reranker). The first row is the original app's retrieval.
SYSTEMS = {
    "Vector only (original)": ("dense", False),
    "BM25 only": ("bm25", False),
    "Hybrid (BM25 + vector)": ("hybrid", False),
    "Vector + reranker": ("dense", True),
    "Hybrid + reranker (new default)": ("hybrid", True),
}
BASELINE, DEFAULT = "Vector only (original)", "Hybrid + reranker (new default)"


def main() -> None:
    lines = (EVAL / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    chunks = load_pdf(PDF)
    for q in questions:
        if not any(is_relevant(c.text, q["evidence"]) for c in chunks):
            raise SystemExit(f"{q['id']}: evidence not found in any chunk. Fix the eval set.")

    index = retrieval.Retriever(chunks, retrieval.load_embedder(), retrieval.load_reranker())
    results, ranks = {}, {}
    for label, (mode, rerank) in SYSTEMS.items():
        found, times = [], []
        index.search("warm up", mode=mode, rerank=rerank)
        for q in questions:
            start = time.perf_counter()
            hits = index.search(q["question"], k=DEPTH, mode=mode, rerank=rerank)
            times.append((time.perf_counter() - start) * 1000)
            found.append(first_relevant_rank([h.chunk.text for h in hits], q["evidence"]))
        ranks[label] = found
        results[label] = {
            "hit@1": hit_rate(found, 1),
            "hit@4": hit_rate(found, retrieval.TOP_K),
            "mrr@10": mrr(found, DEPTH),
            "median_ms": statistics.median(times),
        }

    comparison = {}
    for k in (1, retrieval.TOP_K):
        before = [r is not None and r <= k for r in ranks[BASELINE]]
        after = [r is not None and r <= k for r in ranks[DEFAULT]]
        fixed = [q["id"] for q, b, a in zip(questions, before, after) if a and not b]
        broken = [q["id"] for q, b, a in zip(questions, before, after) if b and not a]
        comparison[f"hit@{k}"] = {"fixed": fixed, "broken": broken, "p_value": sign_test(len(fixed), len(broken))}

    by_type = {
        kind: {
            label: hit_rate([r for q, r in zip(questions, ranks[label]) if q["type"] == kind], 1)
            for label in (BASELINE, DEFAULT)
        }
        | {"n": sum(q["type"] == kind for q in questions)}
        for kind in sorted({q["type"] for q in questions})
    }

    report = {
        "questions": len(questions),
        "chunks": len(chunks),
        "systems": results,
        "baseline_vs_default": comparison,
        "hit@1_by_question_type": by_type,
        "ranks": {q["id"]: {label: ranks[label][i] for label in SYSTEMS} for i, q in enumerate(questions)},
    }
    (EVAL / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    table = ["| Retrieval | Hit@1 | Hit@4 | MRR@10 | Median latency |", "|---|---|---|---|---|"]
    for label, m in results.items():
        latency = "<1 ms" if m["median_ms"] < 1 else f"{m['median_ms']:.0f} ms"
        table.append(f"| {label} | {m['hit@1']:.1%} | {m['hit@4']:.1%} | {m['mrr@10']:.3f} | {latency} |")
    (EVAL / "results.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))
    print(json.dumps({"baseline_vs_default": comparison, "hit@1_by_question_type": by_type}, indent=2))


if __name__ == "__main__":
    main()
