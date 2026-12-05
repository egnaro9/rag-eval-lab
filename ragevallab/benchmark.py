"""Measure the retriever against a public benchmark, in BEIR's format.

The bundled eval suite has six questions. It proves the harness catches a
planted hallucination; it proves nothing about whether the retriever is any
good, because six hand-written questions can be quietly tuned into agreeing
with you.

A public benchmark can't be. SciFact is 5,183 scientific abstracts and 300 test
claims with human relevance judgements, and BM25 scores nDCG@10 ≈ 0.665 on it,
a number published by people who have never heard of this repo. Running the same
metric on the same data makes the retriever's quality checkable instead of
asserted.

    python -m ragevallab.cli benchmark --data ./scifact

Reads BEIR's layout, which is what you get from the public download:

    corpus.jsonl      {"_id", "title", "text"}
    queries.jsonl     {"_id", "text"}
    qrels/test.tsv    query-id \\t corpus-id \\t score   (header row)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional


@dataclass
class BenchmarkData:
    """A loaded BEIR-format dataset."""

    docs: List[dict]                  # {"id", "text"}, title and body joined
    queries: Dict[str, str]           # query id -> text
    qrels: Dict[str, List[str]]       # query id -> relevant doc ids

    def __repr__(self) -> str:  # keeps a REPL honest about size
        return (f"BenchmarkData(docs={len(self.docs)}, "
                f"queries={len(self.queries)}, judged={len(self.qrels)})")


class DatasetError(ValueError):
    """A dataset file is malformed. The message names the file and the line."""


def _jsonl(path: Path) -> Iterator[dict]:
    try:
        with path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise DatasetError(f"{path}:{n}: not valid JSON ({e.msg})") from None
                if not isinstance(obj, dict):
                    raise DatasetError(f"{path}:{n}: expected a JSON object")
                yield obj
    except UnicodeDecodeError as e:
        raise DatasetError(f"{path}: not UTF-8 text (byte offset {e.start})") from None


def _id(rec: dict, path: Path, n: int) -> str:
    """A record's ``_id`` as a string. BEIR ids are strings (some dumps use integers);
    null, booleans, floats, containers and the empty string are refused rather than
    turned into a document called "None" or "True"."""
    v = rec.get("_id")
    if isinstance(v, bool) or not isinstance(v, (str, int)) or str(v).strip() == "":
        raise DatasetError(f"{path}: record {n} needs a non-empty string \"_id\"")
    return str(v)


def load_beir(root: str | Path, split: str = "test") -> BenchmarkData:
    """Load a BEIR-format dataset from disk.

    Only the judged queries are returned. BEIR ships every query in
    `queries.jsonl` (SciFact: 1,109) but judges a subset per split (test: 300).
    Scoring the unjudged ones would silently average in zeros and report a
    retriever as three times worse than it is.

    Malformed input raises DatasetError naming the file and line: a duplicate
    document id, a missing, null, empty or non-string/int `_id`, non-string
    title or text, an empty corpus, a non-integer relevance score, text that is
    not UTF-8, no judged queries at all, a judged query that is missing from
    queries.jsonl, or a query whose text is missing, null, empty or not a
    string. Each of those used to produce either a traceback or, worse, a
    plausible number with exit 0.
    """
    if not isinstance(split, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", split) \
            or ".." in split:
        raise DatasetError(f"split must be a name like 'test' or 'dev', not a path: {split!r}")
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory; expected a BEIR dataset "
                                "(corpus.jsonl, queries.jsonl, qrels/<split>.tsv)")
    corpus_path, queries_path = root / "corpus.jsonl", root / "queries.jsonl"
    qrels_path = root / "qrels" / f"{split}.tsv"
    for p in (corpus_path, queries_path, qrels_path):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found; is {root} a BEIR dataset?")

    docs = []
    seen_ids: set = set()
    for n, d in enumerate(_jsonl(corpus_path), 1):
        doc_id = _id(d, corpus_path, n)
        if doc_id in seen_ids:
            raise DatasetError(f"{corpus_path}: duplicate document id {doc_id!r} (record {n})")
        seen_ids.add(doc_id)
        for key in ("title", "text"):
            if d.get(key) is not None and not isinstance(d[key], str):
                raise DatasetError(f"{corpus_path}: record {n} has a non-string \"{key}\"")
        title, text = (d.get("title") or "").strip(), (d.get("text") or "").strip()
        # Title carries real signal in SciFact; a lexical retriever should see it.
        docs.append({"id": doc_id, "text": f"{title}. {text}".strip(". ")})
    if not docs:
        raise DatasetError(f"{corpus_path}: no documents")

    qrels: Dict[str, List[str]] = {}
    try:
        with qrels_path.open(encoding="utf-8") as fh:
            header = next(fh, "")
            if not header.lower().startswith("query-id"):
                fh.seek(0)                       # some dumps have no header
            start = 2 if header.lower().startswith("query-id") else 1
            for n, line in enumerate(fh, start):
                parts = line.split()
                if len(parts) < 3:
                    continue
                qid, doc_id, score = parts[0], parts[1], parts[2]
                try:
                    rel = int(score)
                except ValueError:
                    raise DatasetError(f"{qrels_path}: line {n}: relevance score {score!r} "
                                       "is not an integer") from None
                if rel > 0:
                    qrels.setdefault(qid, []).append(doc_id)
    except UnicodeDecodeError as e:
        raise DatasetError(f"{qrels_path}: not UTF-8 text (byte offset {e.start})") from None

    if not qrels:
        raise DatasetError(f"{qrels_path}: no judged queries (no line with a relevance score "
                           "above 0); there is nothing to score")

    all_queries = {}
    for n, q in enumerate(_jsonl(queries_path), 1):
        qid = _id(q, queries_path, n)
        text = q.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DatasetError(f"{queries_path}: record {n} needs a non-empty string \"text\"")
        all_queries[qid] = text
    missing = [qid for qid in qrels if qid not in all_queries]
    if missing:
        raise DatasetError(f"{qrels_path}: {len(missing)} judged quer"
                           f"{'y is' if len(missing) == 1 else 'ies are'} missing from "
                           f"{queries_path.name} (first: {', '.join(missing[:3])})")
    queries = {qid: all_queries[qid] for qid in qrels}

    return BenchmarkData(docs=docs, queries=queries, qrels=qrels)


def docs_from_chunks(chunk_ids: Iterable[str]) -> List[str]:
    """Chunk ids -> the document ranking they imply.

    The pipeline retrieves *chunks* (`31715818#0`); SciFact judges *documents*
    (`31715818`). Scoring chunk ids against doc ids would report a flat zero and
    look like a broken retriever rather than a units mismatch.

    A document's rank is its best chunk's rank, and duplicates collapse: three
    chunks of one abstract is one document found, not three. Order is preserved,
    which is the part nDCG cares about.
    """
    seen, out = set(), []
    for cid in chunk_ids:
        # rsplit: the pipeline appends "#<n>", and a document id may itself contain "#".
        doc_id = cid.rsplit("#", 1)[0]
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


STRATEGIES = ("pipeline", "tfidf", "bm25", "hybrid", "hybrid+rerank")


def _doc_ranker(data: BenchmarkData, strategy: str, depth: int):
    """A per-query `query -> [doc_id, ...]` ranking function for a strategy.

    BM25 and hybrid index whole *documents*, the unit SciFact judges, while
    the RAG `pipeline` strategy retrieves *chunks* (the unit answer-generation
    needs) and collapses them. Different granularities for different jobs; the
    table reports both so the tradeoff is visible rather than assumed.
    """
    from .embedder import TfidfEmbedder
    from .retrieval import BM25Index, LexicalReranker, reciprocal_rank_fusion
    from .store import cosine

    docs = {d["id"]: d["text"] for d in data.docs}

    if strategy in ("tfidf", "hybrid", "hybrid+rerank"):
        emb = TfidfEmbedder().fit(list(docs.values()))
        vecs = {i: emb.transform(t) for i, t in docs.items()}

        def tfidf(q):
            qv = emb.transform(q)
            scored = sorted(((i, cosine(qv, v)) for i, v in vecs.items()),
                            key=lambda x: x[1], reverse=True)
            return [i for i, s in scored[:depth] if s > 0]

    if strategy in ("bm25", "hybrid", "hybrid+rerank"):
        bm25 = BM25Index().fit(docs)

    if strategy == "tfidf":
        return tfidf
    if strategy == "bm25":
        return lambda q: [i for i, _ in bm25.search(q, k=depth)]

    def hybrid(q):
        return [i for i, _ in reciprocal_rank_fusion(
            [tfidf(q), [i for i, _ in bm25.search(q, k=depth)]], k=depth)]

    if strategy == "hybrid":
        return hybrid
    reranker = LexicalReranker()
    return lambda q: [i for i, _ in reranker.rerank(
        q, [(i, docs[i]) for i in hybrid(q)], k=depth)]


def run_benchmark(data: BenchmarkData, k: int = 10, max_sentences: int = 2,
                  strategy: str = "pipeline",
                  progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Score a retrieval strategy over a benchmark. Returns BEIR-comparable metrics.

    strategy:
      pipeline       chunk-based TF-IDF (what the RAG pipeline actually does)
      tfidf/bm25     doc-level single retriever
      hybrid         reciprocal-rank fusion of tfidf + bm25
      hybrid+rerank  hybrid, then a lexical reranker over the top candidates

    Retrieves at depth `k * 4` so that, after collapsing chunks to documents (in
    the pipeline strategy) or reranking, there are still k documents to score,
    otherwise near-duplicates crowd the top-k and depress nDCG for a reason that
    has nothing to do with retrieval quality.
    """
    from .evals import ndcg_at_k, precision_at_k, recall_at_k

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")

    n_chunks = len(data.docs)
    if strategy == "pipeline":
        from .pipeline import RagPipeline
        pipe = RagPipeline().ingest({d["id"]: d["text"] for d in data.docs},
                                    max_sentences=max_sentences)
        n_chunks = len(pipe.store)
        rank = lambda q: docs_from_chunks([r.id for r in pipe.retrieve(q, k=k * 4)])  # noqa: E731
    else:
        rank = _doc_ranker(data, strategy, depth=k * 4)

    ndcgs, precs, recalls = [], [], []
    items = list(data.queries.items())
    for n, (qid, text) in enumerate(items, 1):
        gold = data.qrels.get(qid, [])
        ranked = rank(text)[:k]
        ndcgs.append(ndcg_at_k(ranked, gold, k))
        precs.append(precision_at_k(ranked, gold, k))
        recalls.append(recall_at_k(ranked, gold, k))
        if progress and n % 25 == 0:
            progress(n, len(items))

    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0  # noqa: E731
    return {
        f"ndcg@{k}": mean(ndcgs),
        f"precision@{k}": mean(precs),
        f"recall@{k}": mean(recalls),
        "strategy": strategy,
        "n_queries": len(items),
        "n_docs": len(data.docs),
        "n_chunks": n_chunks,
    }
