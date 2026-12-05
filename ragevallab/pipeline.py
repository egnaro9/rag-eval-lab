"""The RAG pipeline: ingest -> chunk -> embed -> store -> retrieve -> answer.

The default answerer is *extractive* and deterministic (it returns the best
retrieved chunk with a citation), so the whole pipeline runs offline. Set
``RAG_LLM=openai`` with ``OPENAI_API_KEY`` to swap in a generative answerer.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from gradecore.grounding import STOPWORDS

from .embedder import TfidfEmbedder, tokenize
from .store import InMemoryVectorStore, Record

# What the extractive answerer says when retrieval found nothing it can stand on.
ABSTAIN_TEXT = "I don't have information to answer that."

# The relevance gate. A retrieved chunk counts as evidence for a question only when it covers at
# least MIN_RELEVANCE of the question's informative words, weighted by IDF (see relevance()).
#
# Calibrated on tests/test_relevance_gate.py: on the demo corpus the best off-topic question
# ("Is water wet?") reaches 0.43 and the weakest on-topic paraphrase reaches 0.75; every eval
# question reaches 1.0. 0.5 sits between them. It is a lexical gate, so it inherits lexical
# limits: no stemming ("supports" does not match "support") and no synonyms.
MIN_RELEVANCE = 0.5

# Question words carry no topic. gradecore's stoplist covers articles and pronouns, not these.
_QUESTION_WORDS = frozenset({
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "does", "do",
    "did", "has", "have", "had", "most", "about", "tell", "me", "there", "any", "much",
    "many", "not", "no", "yes", "if", "please",
})
_STOP = STOPWORDS | _QUESTION_WORDS

# Unicode-aware words for the QUESTION side. The corpus side is [a-z0-9] (the lab tokenizer),
# so a word in another script can never match it and therefore counts as unmatched, rather
# than vanishing and leaving only a common word like "planet" behind.
_WORD_RE = re.compile(r"[^\W_]+")


def _query_terms(text: str) -> List[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOP]


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str


@dataclass
class Answer:
    query: str
    text: str
    citations: List[str] = field(default_factory=list)      # chunk ids
    retrieved: List[str] = field(default_factory=list)       # chunk ids in rank order
    contexts: List[str] = field(default_factory=list)        # chunk texts in rank order


def chunk_document(doc_id: str, text: str, max_sentences: int = 2) -> List[Chunk]:
    """Split a document into small overlapping-ish chunks by sentence groups."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks: List[Chunk] = []
    step = max(1, max_sentences)
    for i in range(0, len(sentences), step):
        group = sentences[i : i + max_sentences]
        if group:
            chunks.append(
                Chunk(id=f"{doc_id}#{len(chunks)}", text=" ".join(group), doc_id=doc_id)
            )
    return chunks


class RagPipeline:
    def __init__(self, embedder: Optional[TfidfEmbedder] = None) -> None:
        self.embedder = embedder or TfidfEmbedder()
        self.store = InMemoryVectorStore()
        self.chunks: Dict[str, Chunk] = {}
        self._df: Counter = Counter()      # chunk document frequency, for the relevance gate
        self._n = 0

    def ingest(self, docs: Dict[str, str], max_sentences: int = 2) -> "RagPipeline":
        all_chunks: List[Chunk] = []
        for doc_id, text in docs.items():
            all_chunks.extend(chunk_document(doc_id, text, max_sentences))
        # Fit IDF on the chunk texts so retrieval scoring is corpus-aware.
        self.embedder.fit([c.text for c in all_chunks])
        for c in all_chunks:
            self.chunks[c.id] = c
            self.store.add(c.id, c.text, self.embedder.transform(c.text), {"doc_id": c.doc_id})
            self._df.update(set(tokenize(c.text)))
        self._n += len(all_chunks)
        return self

    def _idf(self, term: str) -> float:
        return math.log((1 + self._n) / (1 + self._df.get(term, 0))) + 1.0

    def _common(self, term: str) -> bool:
        """In more than half of the chunks: "planet", "sun", "solar", "system" here. Such a
        word says nothing about which chunk answers a question, so it is not evidence."""
        return self._n >= 2 and 2 * self._df.get(term, 0) > self._n

    def relevance(self, query: str, record: Record) -> float:
        """IDF-weighted share of the question's informative words that ``record`` contains.

        Informative = not a stopword, not a question word, not corpus-common. A word the corpus
        has never seen gets the highest IDF, so a question about something absent ("Pluto",
        "moons") cannot be carried by the one familiar word next to it. 0.0 when the question
        has no informative words at all ("planet sun solar system").
        """
        terms = [t for t in dict.fromkeys(_query_terms(query)) if not self._common(t)]
        if not terms:
            return 0.0
        have = set(tokenize(record.text))
        total = sum(self._idf(t) for t in terms)
        return sum(self._idf(t) for t in terms if t in have) / total

    def retrieve(self, query: str, k: int = 4) -> List[Record]:
        if not len(self.store):
            return []
        qvec = self.embedder.transform(query)
        return [rec for rec, _score in self.store.search(qvec, k=k)]

    def answer(self, query: str, k: int = 4) -> Answer:
        # Similarity ranks every chunk, so a top-k exists even for a question the corpus cannot
        # answer. The answerer cites the best-ranked chunk that passes the relevance gate; when
        # none does it abstains, with no citation and no retrieved chunks. When it answers, the
        # full top-k is returned, so the retrieval metrics score the real ranking.
        records = self.retrieve(query, k=k)
        best = next((r for r in records if self.relevance(query, r) >= MIN_RELEVANCE), None)
        if best is None:
            return Answer(query=query, text=ABSTAIN_TEXT)
        contexts = [r.text for r in records]
        retrieved_ids = [r.id for r in records]
        backend = os.environ.get("RAG_LLM", "extractive")
        if backend == "openai":  # pragma: no cover - real path
            text = _openai_answer(query, contexts)
            citations = retrieved_ids[:2]
        else:
            # Deterministic extractive answer: the best relevant chunk, cited.
            text = best.text
            citations = [best.id]
        return Answer(
            query=query,
            text=text,
            citations=citations,
            retrieved=retrieved_ids,
            contexts=contexts,
        )


def _openai_answer(query: str, contexts: List[str]) -> str:  # pragma: no cover
    from openai import OpenAI  # type: ignore

    client = OpenAI()
    ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts))
    msg = (
        "Answer the question using ONLY the context. Cite sources like [0].\n\n"
        f"Context:\n{ctx}\n\nQuestion: {query}\nAnswer:"
    )
    resp = client.chat.completions.create(
        model=os.environ.get("RAG_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": msg}],
        temperature=0,
    )
    return resp.choices[0].message.content or ""
