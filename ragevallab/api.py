"""A thin FastAPI service over the RAG pipeline.

This is an *optional* layer. The lab's core stays dependency-free, and the API
lives behind the ``api`` extra (``pip install -e ".[api]"``), so importing the
pipeline never drags in a web framework.

    POST /query  {query, k}   -> retrieve + extractive answer, with citations
    POST /eval   {k}          -> run the offline eval set (plus the planted
                                 hallucination) and return the metrics
    GET  /healthz             -> liveness

Input limits, all answered with a 4xx and never a 500:

- a request body over ``MAX_BODY_BYTES`` is refused with 413 before it is parsed;
- ``query`` is 1 to ``MAX_QUERY_CHARS`` characters, not blank (whitespace and
  zero-width characters do not count), and must be encodable as UTF-8, so a
  lone surrogate is a 422 rather than a crash while echoing it back;
- ``k`` is a JSON integer from 1 to 20: no strings, booleans, floats, NaN or
  Infinity;
- unknown fields are refused, so a typo is an error rather than a silent default;
- a validation error never echoes the offending input back.

The pipeline is ingested once at startup and reused. ``/eval`` is deterministic,
so its result is computed once per k and reused.
"""
from __future__ import annotations

import copy
import unicodedata
from dataclasses import asdict
from functools import lru_cache

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from . import __version__
from .cli import compute_eval_run
from .data import SAMPLE_DOCS
from .pipeline import RagPipeline

MAX_QUERY_CHARS = 2000
MAX_BODY_BYTES = 64 * 1024


class QueryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS,
                       description="the question to answer from the corpus")
    k: StrictInt = Field(default=4, ge=1, le=20, description="how many chunks to retrieve")

    @field_validator("query")
    @classmethod
    def _real_text(cls, v: str) -> str:
        try:
            v.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("query must be valid Unicode text (no lone surrogates)") from None
        visible = "".join(ch for ch in v if not ch.isspace()
                          and unicodedata.category(ch) not in ("Cf", "Cc"))
        if not visible:
            raise ValueError("query must not be blank")
        return v


class EvalIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: StrictInt = Field(default=4, ge=1, le=20)


class _BodyLimit:
    """ASGI middleware: refuse a body over ``limit`` bytes with 413.

    Checks Content-Length up front and also counts streamed chunks, so a chunked
    upload without a length header is held to the same limit.
    """

    def __init__(self, app, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    too_big = int(value) > self.limit
                except ValueError:
                    too_big = True
                if too_big:
                    return await _send_413(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    raise _TooLarge()
            return msg

        try:
            return await self.app(scope, limited_receive, send)
        except _TooLarge:
            return await _send_413(send)


class _TooLarge(Exception):
    pass


async def _send_413(send) -> None:
    body = b'{"detail":"request body too large"}'
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


@lru_cache(maxsize=20)
def _eval_for(k: int) -> dict:
    return compute_eval_run(k).to_dict()


def create_app() -> FastAPI:
    app = FastAPI(
        title="rag-eval-lab",
        version=__version__,
        summary="Retrieve, answer, and evaluate: the RAG lab as a service.",
        description="A dependency-free RAG pipeline (from-scratch BM25/TF-IDF, "
                    "extractive answerer) with a deterministic eval harness that "
                    "flags a planted hallucination. This wraps it in HTTP.",
    )

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 echoes the rejected input. That turned a NaN into a 500
        # (NaN is not valid JSON to send back) and reflects whatever a caller sent.
        # Location, message and type are enough to fix a request.
        detail = [{"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")),
                   "type": str(e.get("type", ""))} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    # Ingest the demo corpus once; the extractive answerer is deterministic, so
    # the same query always returns the same answer.
    #
    # This runs at import, and that is fine in an isolate: it touches no entropy,
    # no filesystem and no network. SAMPLE_DOCS is a Python literal. Keep it that
    # way. A Cloudflare Worker forbids entropy during isolate startup, so adding
    # a uuid or a random seed here would break the deploy before a single route
    # registered.
    pipe = RagPipeline().ingest(SAMPLE_DOCS)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        """Send the root at the interactive docs, so "/" is not a bare 404."""
        return RedirectResponse(url="/docs")

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict:
        """Liveness. Deliberately touches nothing."""
        return {"status": "ok", "version": __version__}

    @app.post("/query", tags=["rag"])
    async def query(body: QueryIn) -> dict:
        """Retrieve the top-k chunks and return the extractive answer + citations.
        A query that shares no content word with the corpus gets an abstention
        with no citation."""
        return asdict(pipe.answer(body.query, k=body.k))

    @app.post("/eval", tags=["rag"])
    async def run_eval(body: EvalIn | None = None) -> dict:
        """Run the eval set (+ the planted hallucination) and return the run,
        the same shape eval-dashboard renders. The body is optional; a bare POST
        runs with the default k."""
        return copy.deepcopy(_eval_for((body or EvalIn()).k))

    app.add_middleware(_BodyLimit, limit=MAX_BODY_BYTES)
    return app


# Module-level app for ``uvicorn ragevallab.api:app``.
app = create_app()
