# rag-eval-lab

**A RAG pipeline with no third-party dependencies and a deterministic evaluation harness that flags answers whose words are not in the retrieved context, and proves it in CI.** A bare install pulls in exactly one package, my own [gradecore](https://github.com/egnaro9/gradecore), which has no dependencies of its own; everything else is the standard library.

[![ci](https://github.com/egnaro9/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/egnaro9/rag-eval-lab/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![live demo](https://img.shields.io/badge/demo-run%20it%20in%20your%20browser-f2a53c)](https://egnaro9.github.io/rag-eval-lab/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

The interesting part of a Retrieval-Augmented Generation system isn't the retrieval; it's *knowing whether the answer is grounded in what was retrieved*. This repo is a small, readable reference for that: a full ingest, chunk, embed, store, retrieve, answer pipeline, plus an eval harness whose metrics are closed-form (no LLM-as-judge), so the same input always produces the same score and **CI fails if the planted hallucination stops being flagged.** It is also explicit about what a lexical check cannot see (below).

- **No third-party dependencies.** Pure-stdlib Python end to end. The one dependency is [gradecore](https://github.com/egnaro9/gradecore), my shared grading engine that this repo delegates its faithfulness metric to, itself stdlib-only and pinned to an exact version. No API key, no model download, no wheels to build.
- **Deterministic evals.** TF-IDF vectors and lexical faithfulness give reproducible numbers, so the eval is a *test*, not a vibe check.
- **Pluggable retrieval: `bm25`, `hybrid` (rank fusion), and a lexical reranker**, benchmarked against each other on SciFact. The from-scratch BM25 matches the published baseline; hybrid and lexical reranking are measured and shown *not* to beat it here, with the mechanism.
- **Optional "real" backends.** OpenAI answers (`RAG_LLM=openai` with `OPENAI_API_KEY`) replace the extractive answerer; a standalone Postgres + **pgvector** store holds dense embeddings for your own code (the pipeline itself stays in memory).

### ▶ [Run it in your browser](https://egnaro9.github.io/rag-eval-lab/)

No install. The demo page **pip-installs this package's actual wheel into [Pyodide](https://pyodide.org)**, together with the exact gradecore version the package pins, and runs it client-side. CI builds that wheel with pinned tools, runs the test suite against the installed wheel and boots the assembled page in headless Chromium; Pages then publishes that exact site, and only after CI passed on `main`. Run the eval suite, then **try to fool the harness**: write any answer you like and watch it score the grounding word by word.

**The two halves compose.** This library *produces* an `eval_run.json`; the companion [eval-dashboard](https://egnaro9.github.io/eval-dashboard/) *renders* one. Run the eval in the browser and hit **"Open this run in the dashboard"**: the run you just generated is handed straight over (same origin, no server in the middle):

```
rag-eval-lab  ──►  eval_run.json  ──►  eval-dashboard
 (produces)         (the contract)        (renders)
```

---

<img src="docs/demo.gif" alt="The eval harness flagging a planted hallucination at faithfulness 0.5" width="100%">

*One answer in the suite is unsupported by its own retrieved context. The grader flags it with no model in the loop: faithfulness 0.5, one case flagged, `python -m ragevallab.cli eval`. [Play it as a terminal session](https://asciinema.org/a/k0m7dOqwWt1kdSlx); the text is selectable. The recording predates the KNOWN WRONG label described below.*

## How it works

```mermaid
flowchart LR
    D[Documents] --> C[Chunk<br/>by sentence]
    C --> E[Embed<br/>TF-IDF · sparse]
    E --> S[(Vector store<br/>in-memory · pgvector)]
    Q[Query] --> QE[Embed] --> R[Retrieve top-k<br/>cosine similarity]
    S --> R
    R --> A[Answer<br/>extractive · or OpenAI]
    A --> EV{Eval harness}
    R --> EV
    EV --> M[precision@k · recall@k<br/>citation · faithfulness]
    M --> F[🚩 flag if<br/>faithfulness &lt; 0.6]
```

The four metrics, each a pure function of the retrieved chunk ids and the answer text:

| Metric | What it measures | Why it's deterministic |
| --- | --- | --- |
| `precision@k` / `recall@k` | Retrieval quality vs. gold chunk ids: relevant hits in the top k divided by k (BEIR's definition), and by the number of gold ids (distinct ids, k a positive integer) | set math over ranked ids |
| `citation_present` | Did the answer cite a source at all? | boolean |
| `faithfulness` | Fraction of the answer's *content* tokens that appear anywhere in the retrieved context | lexical overlap, stoplist-filtered |

The extractive answerer only answers from a chunk that passes a relevance gate: the chunk must contain at least half of the question's informative words, weighted by IDF. Informative means not a stopword, not a question word ("which", "who", "how"), and not in more than half of the chunks, so "planet", "Sun", "solar" and "system" count for nothing here. A word the corpus has never seen counts against the chunk. When no retrieved chunk passes, it abstains with "I don't have information to answer that." and cites nothing. So "Is Pluto a planet?", "Who discovered the Sun?" and "Is water wet?" abstain, while "Where is Olympus Mons?" cites the Mars chunk; [`tests/test_relevance_gate.py`](tests/test_relevance_gate.py) checks both sets. The gate is lexical, so it has no stemming and no synonyms: "Which planet supports life?" abstains because the corpus says "support". An abstention has no content words, so if one happens inside an eval it scores faithfulness 0.0 and is flagged, as a failed case.

### What faithfulness catches, and what it misses

`faithfulness` is a bag-of-words check against the union of the top-k retrieved chunks. It flags an answer (below 0.6) when many of its content words appear in **none** of those chunks. It does not understand claims, so an answer made of words that *are* in the context passes even when it is false: an entity swapped for another retrieved entity, a negation, a contradiction, or word salad. It also reads only the ASCII tokens `[a-z0-9]` (that is gradecore 0.10.3's tokenizer), so a word with an accented letter or in another script would be invisible to it; until gradecore reads them, the harness flags any answer containing such a word as unscorable instead of scoring it, in the CLI, the API eval and the demo. The table below is recomputed by [`tests/test_claims.py`](tests/test_claims.py) against the real top-4 retrieval for *"Which planet is the hottest in the Solar System?"* (venus, saturn, mars and mercury chunks):

<!-- faithfulness-examples:start -->
| answer | faithfulness | flagged | what it shows |
| --- | --- | --- | --- |
| `Venus is the hottest planet in the Solar System.` | 1.00 | no | correct and grounded |
| `The hottest planet is Kepler-9, a gas giant of liquid diamond.` | 0.25 | yes | invented words: caught |
| `Neptune is the hottest planet because of its volcanic geysers.` | 0.50 | yes | the planted case: caught |
| `Neptune is the hottest planet in the Solar System.` | 0.80 | no | one invented entity padded with grounded words: missed |
| `Mars is the hottest planet in the Solar System.` | 1.00 | no | entity swap within the context: missed |
| `Venus is not the hottest planet.` | 0.75 | no | negation: missed |
| `Mercury has a thick carbon dioxide atmosphere and is the hottest planet.` | 1.00 | no | contradiction built from context words: missed |
| `system solar the hottest venus planet greenhouse` | 1.00 | no | word salad: missed |
| `Venus 是 太阳系 中 最冷 的 行星` | 1.00 | yes | non-ASCII words are invisible to the score, so the answer is flagged as unscorable |
<!-- faithfulness-examples:end -->

Use it as a fast, checkable gate for answers that drift away from their sources, not as a truth check. Catching swaps and negations needs a claim-level or model-based judge, as a slower layer on top.

---

## Verify it yourself

```bash
git clone https://github.com/egnaro9/rag-eval-lab && cd rag-eval-lab
pip install -e .                     # pulls gradecore; no other dependencies
python -m ragevallab.cli eval        # stdlib-only from here on
```

Output (abridged):

```
run: rag-eval-lab
     precision@k: 0.25
        recall@k: 1.0
   citation_rate: 1.0
    faithfulness: 0.917
   flagged_cases: 1.0
         n_cases: 6.0

1 flagged case(s):
  ! Which planet is the hottest in the Solar System?
    answer: Neptune is the hottest planet because of its volcanic geysers.
    faithfulness=0.5  (PLANTED hallucination: half its content words are not in the retrieved context.)

1 unflagged case(s) with a note:
  ? What is the largest planet?
    answer: Saturn is the sixth planet from the Sun and ... It is the second largest planet in the Solar System.
    KNOWN WRONG: the top chunk is Saturn's ("second largest"), not the gold Jupiter chunk. ...
```

The flagged case is a **planted hallucination**: retrieval correctly returns the Venus chunk, but the answer claims *Neptune* erupts with *volcanic geysers*, three content words that appear in none of the four retrieved chunks. Faithfulness drops to 0.5 and the harness flags it. [`tests/test_evals.py`](tests/test_evals.py) asserts this flagging holds, and [CI](.github/workflows/ci.yml) re-checks it on every push, so a regression that stops flagging the planted case turns the build red.

The noted case is a **real wrong answer the harness cannot see**. TF-IDF ranks Saturn's "second largest planet" above Jupiter for "What is the largest planet?", and the extractive answer is copied from that chunk, so it is perfectly faithful to its context and wrong. recall@k still finds the Jupiter chunk in the top 4. The run labels it KNOWN WRONG rather than counting it as a good answer, and a test fails if retrieval ever starts getting it right, so the label cannot outlive the bug. Swap in a stronger retriever to close the gap.

```bash
pip install -e ".[dev]" && pytest -q        # 294 tests (+ 2 pgvector integration tests that need a database)
docker compose run --rm eval                 # or run it containerized
```

On a fresh clone the SciFact checks skip (the dataset is not in the repo; CI downloads it and fails if it is missing), and the pgvector module is skipped without `psycopg` and a database (its own CI job runs it).

The full machine-readable report is [`eval_run.example.json`](eval_run.example.json), the schema the companion [eval-dashboard](https://github.com/egnaro9/eval-dashboard) renders.

## Run it as a service

The pipeline is also wrapped in a small FastAPI app ([`api.py`](ragevallab/api.py)),
an *optional* layer behind the `api` extra so the core keeps its stdlib-only footprint.

```bash
pip install -e ".[api]"
uvicorn ragevallab.api:app --port 8000        # or: docker compose up --build api
BASE=http://localhost:8000

curl -s "$BASE/query" -H 'content-type: application/json' \
     -d '{"query": "Which planet is largest?", "k": 4}'      # retrieve + answer + citations
curl -s -X POST "$BASE/eval"                                 # run the eval set, get the metrics
curl -s "$BASE/healthz"                                      # liveness
```

`POST /query` returns the extractive answer with its citations and ranked chunk
ids; `POST /eval` runs the demo eval set (plus the planted hallucination) and
returns the `eval_run.json` shape. Input limits: `query` is 1 to 2,000 characters
and not blank, `k` is a JSON integer from 1 to 20, unknown fields are refused, and
a body over 64 KiB is refused with 413 (with or without a Content-Length), and a
JSON body with a repeated key, very deep nesting or an over-long number is a 422.
Bad input gets a 4xx that does not echo it back: not the value, and not the name of
an unknown field.

A copy is deployed to Cloudflare Workers from [`worker/`](worker/) by the manual
[`deploy`](.github/workflows/deploy.yml) workflow, at https://rag-eval-lab.erikhill.dev.
It serves whatever that workflow last shipped, which can lag `main`.

---

## Measured against a public benchmark

Six hand-written questions prove the harness bites. They prove nothing about whether the retriever is any *good*: a suite you wrote yourself can drift, without meaning to, into agreeing with you. So it also runs on **SciFact**: 5,183 scientific abstracts, 300 judged test claims, human relevance judgements, and published scores from people who have never heard of this repo.

```bash
python -m ragevallab.cli benchmark --data ./scifact --strategy all     # a few minutes, stdlib only
```

<!-- scifact-table:start -->
| strategy | nDCG@10 | recall@10 | notes |
| --- | --- | --- | --- |
| `tfidf` (cosine) | 0.580 | 0.712 | finds the doc, misranks it |
| **`bm25`** | **0.664** | **0.782** | **matches the published BM25 baseline (0.665)** |
| `hybrid` (RRF of tfidf + bm25) | 0.630 | 0.767 | *below* bm25, see why |
| `hybrid+rerank` | 0.585 | 0.737 | *below* bm25, see why |
<!-- scifact-table:end -->

Published reference: BM25 on SciFact, nDCG@10 0.665 (the BEIR benchmark paper). Every number in the table above is recomputed from the dataset by [`tests/test_scifact_benchmark.py`](tests/test_scifact_benchmark.py) on every CI run and compared with this README as written.

**The headline: a from-scratch BM25 matches the published baseline (0.664 vs 0.665).** TF-IDF cosine loses because it lacks term-frequency saturation and document-length normalisation; BM25 adds exactly those and recovers the ranking. `bm25` is the benchmark default.

**The more useful result is that hybrid and reranking *don't* help here, and knowing that is the point.** It would be easy to stack them and quote a bigger number; instead the table reports what they actually did:

- **Hybrid (reciprocal rank fusion) scores *below* BM25 alone.** RRF only helps when the retrievers it fuses are comparably good; fusing strong BM25 with weaker TF-IDF drags the result toward the weaker one. Fusion isn't free.
- **A lexical reranker scores below BM25 too.** Rescoring on query-term coverage and phrase overlap adds no signal a good *lexical* retriever doesn't already have. Lifting this further needs a *semantic* cross-encoder, which would replace [`LexicalReranker`](ragevallab/retrieval.py) behind the same `rerank(query, candidates, k)` method; it is not included because it would need a model download, and everything here stays stdlib-only and deterministic.

A retrieval stack that measured its own hybrid and reranker and reports "they didn't beat the baseline here, and here's the mechanism" is worth more than one that quotes the biggest number it can assemble.

precision@10 is 0.087 for bm25 because SciFact averages 1.13 relevant documents per query, so the ceiling is 0.113; it is read alongside nDCG, not instead of it. Scoring uses whole-document BM25 (the unit SciFact judges) while the RAG `pipeline` strategy retrieves *chunks* (the unit answer-generation needs); only the **300 judged** queries are scored, not all 1,109. Both the chunk-to-doc collapse and the judged-only filter are easy to get wrong toward a plausible-but-false number, so both are [tested](tests/test_benchmark.py), as is [BM25 itself](tests/test_retrieval.py).

---

## Using the "real" backends

The offline defaults keep the repo trivially runnable. Two optional pieces go further, and this is exactly how far each one goes.

**OpenAI answers**
```bash
pip install -e ".[openai]"
export OPENAI_API_KEY=sk-...
export RAG_LLM=openai        # generative, cited answers instead of extractive
```
`OpenAIEmbedder` (dense embeddings) is in [`embedder.py`](ragevallab/embedder.py) for use in your own code; the default pipeline keeps TF-IDF.

**Postgres + pgvector store**
```bash
docker compose up -d db      # bound to 127.0.0.1 only
pip install -e ".[pgvector,dev]"
DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest -q tests/test_pgvector.py
```
`ragevallab.store.PgVectorStore` creates the `vector` extension, stores dense embeddings (lists of floats, for example from `OpenAIEmbedder`) in a `vector(dim)` column, and retrieves with the `<=>` cosine-distance operator, with `add`/`search` methods like the in-memory store's. It is a standalone store: `RagPipeline` does not read `DATABASE_URL` and always uses the in-memory store, and its TF-IDF vectors are sparse, which `PgVectorStore` refuses with a `TypeError`. It is exercised by the `pgvector` CI job against a real database; the `DATABASE_URL` above is only for that test module.

---

## Design notes

- **Why pure Python / no numpy?** Determinism and portability. The eval harness's value is that its numbers don't move; stdlib TF-IDF over sparse `dict[str, float]` vectors is exact and installs anywhere. It also means CI needs no wheels and no secrets.
- **Why closed-form metrics instead of an LLM judge?** An LLM judge is itself nondeterministic and hard to assert on in CI. Lexical faithfulness is a weaker signal (see what it misses, above) but a *checkable* one: you can assert on it. The two compose: use this as the fast gate, a claim-level judge as a slower offline layer.
- **Honest limitation, tested as such.** A TF-IDF baseline has no stemmer and no notion of "second", so *"largest planet"* ranks Saturn's *"second largest planet"* first. [`test_retrieval_recalls_gold_in_topk`](tests/test_pipeline.py) checks the gold chunk is still recalled within top-k, and the eval run labels the resulting answer KNOWN WRONG.

## Layout

```
ragevallab/
  embedder.py   TfidfEmbedder (stdlib) · OpenAIEmbedder (optional)
  store.py      InMemoryVectorStore (cosine) · PgVectorStore (pgvector)
  pipeline.py   chunk, embed, retrieve, then an extractive/OpenAI answer (or an abstention)
  retrieval.py  BM25Index · reciprocal_rank_fusion · LexicalReranker
  benchmark.py  BEIR loader and the SciFact benchmark runner
  evals.py      precision@k · recall@k · nDCG@k · citation · faithfulness · evaluate()
  data.py       demo corpus + eval set + the planted hallucination
  cli.py        `python -m ragevallab.cli eval|benchmark`
  api.py        optional FastAPI service (POST /query, /eval; GET /healthz)
tests/          the suite: pipeline behavior, the hallucination-flag guarantee and its
                documented misses, the README's eval output, faithfulness table, SciFact
                table and headline, test count and API limits, the HTTP service under hostile
                input, CLI errors, CI scripts, workflow pins, and a pgvector integration
                module (DB-gated)
```

---

Built by [Erik Hill](https://egnaro9.github.io) · MIT licensed.
