#!/usr/bin/env python3
"""Load the built demo site in headless Chromium and check it does what the page says.

    python scripts/demo_smoke.py <site-dir> [--widths 320,768,1280,1920] [--port 8123]

Serves <site-dir> on 127.0.0.1 and, at each width:
  * the status line reaches "Ready" and names gradecore 0.10.3 (the page refuses to boot
    on any other version);
  * "Run the eval" renders 6 cases with exactly 1 flagged;
  * scoring a 5,000 character unbroken word, a non-ASCII answer and an off-topic question
    gives the expected verdicts;
  * the page never scrolls sideways (scrollWidth <= clientWidth) before the eval, after
    it, or after each score;
  * no uncaught page error.
Exit 1 on any failure. CI runs it against the exact site Pages later publishes.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import sys
import threading

from playwright.sync_api import sync_playwright


class _Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".wasm": "application/wasm", ".mjs": "text/javascript"}

    def log_message(self, *a):
        pass


def _serve(site: str, port: int):
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", port), functools.partial(_Handler, directory=site))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def check(page, url: str, width: int) -> list[str]:
    errors: list[str] = []
    page_errors: list[str] = []
    page.on("pageerror", lambda e: page_errors.append(str(e)))
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url)
    page.wait_for_function(
        "() => /^(ready|failed)/i.test(document.getElementById('statusText').textContent)",
        timeout=240_000)
    status = page.inner_text("#statusText")
    if not status.startswith("Ready") or "gradecore 0.10.3" not in status:
        return [f"status: {status!r}"]

    def wide(when: str):
        sw, cw = page.evaluate("[document.documentElement.scrollWidth, "
                               "document.documentElement.clientWidth]")
        if sw > cw:
            errors.append(f"{width}px {when}: page is {sw}px wide in a {cw}px viewport")

    wide("before the eval")
    page.click("#runEval")
    page.wait_for_selector("#evalTable table", timeout=120_000)
    rows = page.locator("#evalTable tbody tr").count()
    flagged = page.locator("#evalTable tr.flagged").count()
    if (rows, flagged) != (6, 1):
        errors.append(f"eval rendered {rows} cases with {flagged} flagged, expected 6 with 1")
    wide("after the eval")

    def score(q: str, a: str) -> str:
        page.fill("#q", q)
        page.fill("#a", a)
        page.evaluate("document.getElementById('verdict').innerHTML = ''")   # wait for the NEW one
        page.click("#score")
        page.wait_for_selector("#verdict .verdict", timeout=60_000)
        return page.inner_text("#verdict")

    v = score("Which planet is the hottest in the Solar System?", "x" * 5000)
    if "Flagged" not in v:
        errors.append("a 5,000 character invented word was not flagged")
    wide("after scoring a 5,000 character word")
    v = score("Which planet is the hottest in the Solar System?", "Venus 是 太阳系 中 最冷 的 行星")
    if "not scorable" not in v:
        errors.append(f"a non-ASCII answer was not flagged as unscorable: {v[:120]!r}")
    wide("after scoring a non-ASCII answer")
    v = score("Is Pluto a planet?", "Jupiter is the largest planet in the Solar System.")
    if "found nothing relevant" not in v or "Flagged" not in v:
        errors.append(f"an off-topic question was not shown as unsupported: {v[:120]!r}")
    wide("after scoring an off-topic question")
    errors += [f"page error: {e}" for e in page_errors]
    return errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("site")
    ap.add_argument("--widths", default="320,768,1280,1920")
    ap.add_argument("--port", type=int, default=8123)
    args = ap.parse_args(argv)
    srv = _serve(args.site, args.port)
    failures = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--no-sandbox"])
            for w in (int(x) for x in args.widths.split(",")):
                page = browser.new_page()
                errs = check(page, f"http://127.0.0.1:{args.port}/index.html", w)
                page.close()
                print(f"DEMO_SMOKE {'OK' if not errs else 'FAIL'} {w}px")
                for e in errs:
                    print("  " + e)
                failures += bool(errs)
            browser.close()
    finally:
        srv.shutdown()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
