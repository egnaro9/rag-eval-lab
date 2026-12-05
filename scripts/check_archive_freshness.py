#!/usr/bin/env python3
"""Fail if this suite's newest published run in eval-history has gone stale.

Why this exists. From 2026-08-30 to 2026-10-10 nothing was recorded, and every component
behaved correctly the whole time. The writer skipped because DATABASE_URL was empty, which
is right for a fork. eval-history's daily export connected, read the database, published,
and verified the served bytes by sha256, all green. The step here printed the newest date on
every run and asserted nothing, so a frozen pipeline and a working one looked identical.

Nobody's contract said "a row should have appeared recently." That is the gap, and freshness
is the only assertion that closes it: every other check can pass over a dead pipeline.

Exits 1 when the newest run for the suite is older than the limit, or when the archive cannot
be read. An unreachable archive is not a fresh one. It runs in its own workflow
(.github/workflows/freshness.yml), so a stale archive turns that workflow red without
blocking a library change.

    python scripts/check_archive_freshness.py --suite rag-eval-lab --max-age-days 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_API = "https://erikhill.dev/eval-history"


def loud(msg: str) -> None:
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::error title=eval-history archive is stale::{msg}", file=sys.stderr)
    else:
        print(f"ERROR: {msg}", file=sys.stderr)


def _finite_positive(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    # nan compares false with everything and inf accepts any age, so either one made a
    # ten-day-old archive print "ok".
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number above 0, got {text}")
    return v


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--api", default=os.environ.get("EVAL_HISTORY_API", DEFAULT_API))
    ap.add_argument("--max-age-days", type=_finite_positive, default=3.0,
                    help="the export is daily; GitHub's daily cron lands 4 to 7 hours late, "
                         "so anything beyond a couple of days means writes stopped")
    return ap.parse_args(argv)


# A clock skew allowance for "newest row is in the future". Anything beyond it is a bad row,
# not a fresh one: a 2099 timestamp used to pass because a negative age is under any limit.
FUTURE_SLACK = dt.timedelta(minutes=10)


def verdict(payload, suite: str, max_age_days: float, now: dt.datetime):
    """(fresh, message). Pure, so every malformed shape is testable. Never raises."""
    if isinstance(payload, dict):
        rows = payload.get("runs")
    else:
        rows = payload
    if not isinstance(rows, list):
        return False, f"the archive is not a list of runs (got {type(rows).__name__})"
    mine = [r for r in rows if isinstance(r, dict) and r.get("name") == suite]
    if not mine:
        return False, (f"the archive has no runs at all for suite {suite!r} "
                       f"({len(rows)} runs published across every suite)")

    stamps = []
    for r in mine:
        stamp = r.get("created_at")
        if not isinstance(stamp, str):
            return False, f"a {suite} run has a non-string created_at: {stamp!r}"
        try:
            when = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            return False, f"a {suite} run has an unparseable created_at: {stamp!r}"
        if when.tzinfo is None:
            return False, f"a {suite} run has a created_at with no time zone: {stamp!r}"
        stamps.append((when, stamp))

    when, stamp = max(stamps)
    if when > now + FUTURE_SLACK:
        return False, f"the newest {suite} run is dated in the future ({stamp}); the archive is wrong"
    days = (now - when).total_seconds() / 86400
    summary = f"{len(mine)} {suite} runs published, newest {stamp} ({days:.1f} days old)"
    if days > max_age_days:
        return False, (f"{summary}. That is over the {max_age_days} day limit. The export is "
                       "daily, so the rows are not arriving: check that DATABASE_URL is set on "
                       "this repository.")
    return True, f"{summary}. ok: within the {max_age_days} day limit"


def main(argv=None) -> int:
    args = parse_args(argv)
    url = args.api.rstrip("/") + "/runs.json"
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        # urlopen also reads file:// and ftp://, and a local file is not the archive.
        loud(f"--api must be an http(s) URL, got {args.api!r}")
        return 2
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError, TimeoutError,
            OSError, ValueError, RecursionError) as e:
        # Deliberately not a pass. The old step ended in `|| echo ...`, so an unreachable
        # archive printed a reassuring sentence and returned echo's exit status.
        loud(f"could not read {url}: {type(e).__name__}")
        return 1

    fresh, msg = verdict(payload, args.suite, args.max_age_days, dt.datetime.now(dt.timezone.utc))
    if not fresh:
        loud(msg)
        return 1
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
