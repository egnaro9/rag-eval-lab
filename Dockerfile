# The lab core is stdlib-only plus one PyPI dependency (gradecore). This image adds
# the optional HTTP service (api) and the dev extra (pytest) so `docker run ... pytest`
# works too. Nothing here needs git: gradecore is a pinned PyPI release.
# Pinned by digest (python:3.12-slim as of 2026-12-05): a tag moves, a digest does not.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

WORKDIR /app
COPY . /app

RUN python -m pip install --no-cache-dir -e ".[api,dev]"

EXPOSE 8000
# Default stays the eval (so CI's `docker run <image>` still checks the harness).
# To serve the API instead, which is what compose does:
#   docker run -p 127.0.0.1:8000:8000 <image> uvicorn ragevallab.api:app --host 0.0.0.0 --port 8000
CMD ["python", "-m", "ragevallab.cli", "eval", "--out", "/app/eval_run.json"]
