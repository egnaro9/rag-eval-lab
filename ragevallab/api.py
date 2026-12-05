"""A thin FastAPI service over the RAG pipeline.

This is an *optional* layer. The lab's core stays dependency-free, and the API
lives behind the ``api`` extra (``pip install -e ".[api]"``), so importing the
pipeline never drags in a web framework.

    POST /query  {query, k}   -> retrieve + extractive answer, with citations
    POST /eval   {k}          -> run the offline eval set (plus the planted
                                 hallucination) and return the metrics
    GET  /healthz             -> liveness

Input limits, all answered with a 4xx and never a 500:

- a request body over ``MAX_BODY_BYTES`` is refused with 413 before it is parsed,
  whether it declares a Content-Length or arrives chunked;
- a JSON body with a repeated key, nesting deeper than ``MAX_JSON_DEPTH`` or an
  integer too long to parse is a 422, not a silent last-key-wins or a 400;
- ``query`` is 1 to ``MAX_QUERY_CHARS`` characters, not blank (whitespace,
  zero-width, combining-only and blank-looking filler characters do not count),
  and must be encodable as UTF-8, so a lone surrogate is a 422 rather than a crash;
- ``k`` is a JSON integer from 1 to 20: no strings, booleans, floats, NaN or
  Infinity;
- unknown fields are refused, so a typo is an error rather than a silent default;
- a validation error never echoes the input back: not the value, and not an
  unknown field's name. ``loc`` is ``["body"]``, or ``["body", "query"|"k"]`` for
  the two documented fields.

The pipeline is ingested once at startup and reused. ``/eval`` is deterministic,
so its result is computed once per k and reused.
"""
from __future__ import annotations

import copy
import json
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
MAX_JSON_DEPTH = 32
_FIELDS = ("query", "k")

# Characters that render as nothing but are letters or symbols to Unicode, so a "not blank"
# check built on categories alone lets them through.
_BLANK_LOOKING = frozenset("\u3164\u2800\u115f\u1160\uffa0\u17b4\u17b5\u180e")


def _visible(ch: str) -> bool:
    if ch.isspace() or ch in _BLANK_LOOKING:
        return False
    return unicodedata.category(ch)[0] in "LNPS"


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
        if not any(_visible(ch) for ch in v):
            raise ValueError("query must not be blank")
        return v


class EvalIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: StrictInt = Field(default=4, ge=1, le=20)


class _BodyLimit:
    """ASGI middleware: read the whole body first, then decide.

    A body over ``limit`` bytes is a 413, whether it declared a Content-Length or arrived
    chunked. Counting inside ``receive`` is not enough: FastAPI's parser catches the error
    and turns it into a 400, so the 413 has to be sent before the app sees the request.
    A JSON body is then pre-parsed once, strictly (see ``_strict_json_error``), and a
    malformed one is a 422 with a generic location. The app then receives the same bytes.
    """

    def __init__(self, app, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        ctype = b""
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    too_big = int(value) > self.limit
                except ValueError:
                    too_big = True
                if too_big:
                    return await _send_json(send, 413, {"detail": "request body too large"})
            elif name == b"content-type":
                ctype = value.lower()

        chunks, seen = [], 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return None
            body = msg.get("body", b"")
            seen += len(body)
            if seen > self.limit:
                return await _send_json(send, 413, {"detail": "request body too large"})
            chunks.append(body)
            if not msg.get("more_body", False):
                break
        whole = b"".join(chunks)

        if whole and ctype.startswith(b"application/json"):
            problem = _strict_json_error(whole)
            if problem:
                return await _send_json(send, 422, {"detail": [
                    {"loc": ["body"], "msg": problem, "type": "json_invalid"}]})

        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": whole, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _depth(obj, limit: int) -> bool:
    """True when ``obj`` nests deeper than ``limit``. Iterative, so it cannot recurse."""
    stack = [(obj, 1)]
    while stack:
        cur, d = stack.pop()
        if d > limit:
            return True
        if isinstance(cur, dict):
            stack.extend((v, d + 1) for v in cur.values())
        elif isinstance(cur, list):
            stack.extend((v, d + 1) for v in cur)
    return False


def _strict_json_error(raw: bytes) -> str | None:
    """A generic reason the body is not acceptable JSON, or None. Never quotes the body."""
    try:
        obj = json.loads(raw, object_pairs_hook=_no_duplicates)
    except RecursionError:
        return "JSON nests too deeply"
    except ValueError as e:
        if "duplicate key" in str(e):
            return "JSON object has a repeated key"
        if "integer string conversion" in str(e) or "Exceeds the limit" in str(e):
            return "JSON number is too long"
        return None                # plain syntax errors: FastAPI's own 422 handles them
    if _depth(obj, MAX_JSON_DEPTH):
        return "JSON nests too deeply"
    return None


async def _send_json(send, status: int, payload) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


def _generic(err: dict) -> dict:
    loc = list(err.get("loc", ()))
    field = loc[1] if len(loc) > 1 and loc[0] == "body" else None
    etype = str(err.get("type", ""))
    if field in _FIELDS:
        return {"loc": ["body", field], "msg": str(err.get("msg", ""))[:200], "type": etype}
    if etype == "extra_forbidden":
        return {"loc": ["body"], "msg": "unknown field (only query and k are accepted)",
                "type": etype}
    return {"loc": ["body"], "msg": "request body is not a valid JSON object of the expected shape",
            "type": etype}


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
        # (NaN is not valid JSON to send back) and reflects whatever a caller sent,
        # including the NAME of an unknown field, which is caller-controlled text.
        # So: no input, and a location that names only the two documented fields.
        return JSONResponse(status_code=422, content={"detail": [_generic(e) for e in exc.errors()]})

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
        When no retrieved chunk passes the relevance gate (pipeline.MIN_RELEVANCE),
        the answer is an abstention with no citation."""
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
