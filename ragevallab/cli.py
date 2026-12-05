"""Command-line entry point.

    python -m ragevallab.cli eval [--k 4] [--out eval_run.json]

Runs the offline RAG pipeline over the demo eval set, appends one *planted*
hallucination case to prove the harness bites, and writes a JSON report that
the companion eval-dashboard can render.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import List

from .data import EVAL_SET, PLANTED, SAMPLE_DOCS
from .evals import (CaseResult, EvalRun, _note, evaluate, faithfulness, grade_answer,
                    precision_at_k, recall_at_k)
from .pipeline import Answer, RagPipeline


def _build_planted_case(pipe: RagPipeline, k: int, threshold: float) -> CaseResult:
    """Retrieve real context but return the hallucinated answer, then score it."""
    real = pipe.answer(PLANTED["q"], k=k)
    faith = faithfulness(PLANTED["hallucinated_answer"], real.contexts)
    g = grade_answer(PLANTED["hallucinated_answer"], real.contexts, threshold)
    return CaseResult(
        q=PLANTED["q"],
        answer=PLANTED["hallucinated_answer"],
        retrieved=real.retrieved,
        citations=real.citations,
        scores={
            "precision@k": round(precision_at_k(real.retrieved, PLANTED["gold_ids"], k), 3),
            "recall@k": round(recall_at_k(real.retrieved, PLANTED["gold_ids"], k), 3),
            "citation": 1.0 if real.citations else 0.0,
            "faithfulness": round(faith, 3),
        },
        flagged=g["flagged"],
        note=_note(PLANTED["note"], g["unscorable"]),
    )


def compute_eval_run(k: int = 4) -> EvalRun:
    """Run the offline eval set plus the planted hallucination and return the
    scored run, no file I/O, so the API service can reuse it verbatim."""
    pipe = RagPipeline().ingest(SAMPLE_DOCS)
    run = evaluate(EVAL_SET, lambda q: pipe.answer(q, k=k), k=k)
    # Append the planted hallucination and refresh the aggregate metrics.
    run.cases.append(_build_planted_case(pipe, k, threshold=0.6))
    run.metrics["n_cases"] = float(len(run.cases))
    run.metrics["flagged_cases"] = float(sum(1 for c in run.cases if c.flagged))
    for key, mkey in (
        ("faithfulness", "faithfulness"),
        ("precision@k", "precision@k"),
        ("recall@k", "recall@k"),
        ("citation", "citation_rate"),
    ):
        vals = [c.scores[key] for c in run.cases]
        run.metrics[mkey] = round(sum(vals) / len(vals), 3) if vals else 0.0
    return run


class OutputError(Exception):
    """--out cannot be written. Raised before any work is done where possible."""


def _check_out(out: str) -> None:
    """Fail before a long run, not after it, when --out cannot be written."""
    if os.path.isdir(out):         # follows a symlink: a link to a directory is refused too
        raise OutputError(f"--out {out} is a directory; give a file path")
    parent = os.path.dirname(os.path.abspath(out))
    if not os.path.isdir(parent):
        raise OutputError(f"--out {out}: directory {parent} does not exist")
    if not os.access(parent, os.W_OK):
        raise OutputError(f"--out {out}: directory {parent} is not writable")


def write_json_atomic(out: str, obj) -> None:
    """Write to a temp file beside ``out``, then rename over it.

    A crash midway leaves the previous file intact instead of a truncated one, and
    the rename replaces a symlink at ``out`` rather than writing through it to
    whatever it points at.
    """
    _check_out(out)
    parent = os.path.dirname(os.path.abspath(out))
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(out)}.", suffix=".tmp", dir=parent)
    try:
        # mkstemp creates 0600; give the result the permissions a plain open() would.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, out)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def run_eval(k: int = 4, out: str = "eval_run.json") -> EvalRun:
    _check_out(out)
    run = compute_eval_run(k)
    write_json_atomic(out, run.to_dict())
    return run


def _print_summary(run: EvalRun) -> None:
    print(f"run: {run.run}")
    for key, val in run.metrics.items():
        print(f"  {key:>14}: {val}")
    flagged = [c for c in run.cases if c.flagged]
    if flagged:
        print(f"\n{len(flagged)} flagged case(s):")
        for c in flagged:
            print(f"  ! {c.q}")
            print(f"    answer: {c.answer}")
            print(f"    faithfulness={c.scores['faithfulness']}  ({c.note})")
    noted = [c for c in run.cases if c.note and not c.flagged]
    if noted:
        print(f"\n{len(noted)} unflagged case(s) with a note:")
        for c in noted:
            print(f"  ? {c.q}")
            print(f"    answer: {c.answer}")
            print(f"    {c.note}")


def run_bench(data_dir: str, k: int = 10, split: str = "test",
              strategy: str = "bm25", out: str | None = None) -> dict:
    """Score retrieval strategies on a public benchmark, next to the references.

    strategy="all" runs every strategy and prints the comparison table, the
    honest way to show that BM25 matches the published baseline while fusion and
    lexical reranking don't beat it on this lexical task.
    """
    from .benchmark import STRATEGIES, load_beir, run_benchmark

    if out:
        _check_out(out)
    data = load_beir(data_dir, split=split)
    print(f"loaded {len(data.docs)} docs, {len(data.queries)} judged queries ({split})\n")

    def tick(n: int, total: int) -> None:
        print(f"  {n}/{total}", end="\r", flush=True)

    strategies = list(STRATEGIES) if strategy == "all" else [strategy]
    # Progress ticks only make sense for a single slow run; in table mode they'd
    # interleave with the rows.
    ticker = None if strategy == "all" else tick
    results = {}
    print(f"  {'strategy':16} {'ndcg@'+str(k):>9} {'recall@'+str(k):>10} {'prec@'+str(k):>8}")
    print("  " + "-" * 45)
    for s in strategies:
        r = run_benchmark(data, k=k, strategy=s, progress=ticker)
        if ticker:
            print(" " * 24, end="\r")         # clear the progress tick, single-run mode only
        print(f"  {s:16} {r[f'ndcg@{k}']:>9} {r[f'recall@{k}']:>10} {r[f'precision@{k}']:>8}", flush=True)
        results[s] = r

    print("\n  for reference, published on SciFact (BEIR paper): BM25 ndcg@10 0.665")

    if out:
        write_json_atomic(out, results if strategy == "all" else results[strategy])
        print(f"\nwrote {out}")
    return results if strategy == "all" else results[strategy]


def _positive_int(text: str) -> int:
    try:
        k = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if k < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {k}")
    return k


def main(argv: List[str] | None = None) -> int:
    from .benchmark import STRATEGIES, DatasetError

    parser = argparse.ArgumentParser(prog="ragevallab", description="RAG eval lab")
    sub = parser.add_subparsers(dest="cmd")
    ev = sub.add_parser("eval", help="run the eval suite and write a JSON report")
    ev.add_argument("--k", type=_positive_int, default=4, help="chunks retrieved per question (>= 1)")
    ev.add_argument("--out", default="eval_run.json")

    bm = sub.add_parser("benchmark", help="score the retriever on a BEIR-format dataset")
    bm.add_argument("--data", required=True, help="dataset dir (corpus.jsonl, queries.jsonl, qrels/)")
    bm.add_argument("--k", type=_positive_int, default=10, help="nDCG@k (10 is what BEIR reports)")
    bm.add_argument("--split", default="test")
    bm.add_argument("--strategy", default="bm25", choices=[*STRATEGIES, "all"])
    bm.add_argument("--out", default=None, help="write metrics as JSON")

    args = parser.parse_args(argv)

    try:
        if args.cmd == "eval":
            run = run_eval(k=args.k, out=args.out)
            _print_summary(run)
            print(f"\nwrote {args.out}")
            return 0
        if args.cmd == "benchmark":
            run_bench(args.data, k=args.k, split=args.split, strategy=args.strategy, out=args.out)
            return 0
    except (OutputError, DatasetError, FileNotFoundError) as e:
        print(f"ragevallab: error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"ragevallab: error: {e.strerror or e}: {e.filename or ''}".rstrip(": "), file=sys.stderr)
        return 2
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
