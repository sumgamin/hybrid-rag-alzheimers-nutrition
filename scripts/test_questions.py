"""Ask the running API a set of test questions and save every answer.

Usage (with uvicorn running in another terminal):
    python scripts/test_questions.py              # reranking on (server default)
    python scripts/test_questions.py --no-rerank  # same questions without reranking
    python scripts/test_questions.py --url http://<server>:8000   # a deployed copy

Answers go to logs/test_run_<time>.json (git-ignored); a short summary prints as it goes.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import httpx

# Each question checks something specific (in brackets).
QUESTIONS = [
    # Core topics the library should cover well
    ("Does the Mediterranean diet slow cognitive decline?", "core: diet pattern"),
    ("Which vitamins are linked to cognitive decline?", "core: broad list question"),
    ("What is the MIND diet and how is it related to dementia risk?", "core: named diet"),
    ("Does omega-3 or fish oil supplementation improve cognition in older adults?", "core: supplement trials"),
    ("Is a ketogenic diet beneficial for people with Alzheimer's disease?", "core: intervention"),
    ("Does intermittent fasting or time-restricted eating affect cognitive function?", "core: eating timing"),
    ("How might the gut microbiome link diet and Alzheimer's disease?", "mechanism question"),
    ("Are flavonoids or other polyphenols associated with lower dementia risk?", "specific nutrient class"),
    ("Is high sugar or ultra-processed food intake linked to dementia?", "harmful foods"),
    # Keyword-heavy: exact terms should help BM25
    ("homocysteine folic acid vitamin B12 randomized trial cognition", "keyword-style query"),
    # Edge cases
    ("What is the best treatment for Parkinson's disease?", "partly out of scope: should admit limits"),
    ("What is the capital of France?", "out of scope: should say not found"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--no-rerank", action="store_true", help="turn reranking off for this run")
    args = parser.parse_args()

    out_dir = Path("logs")
    out_dir.mkdir(exist_ok=True)
    label = "no_rerank" if args.no_rerank else "rerank"
    out_file = out_dir / f"test_run_{datetime.now():%Y%m%d_%H%M%S}_{label}.json"

    results = []
    with httpx.Client(base_url=args.url, timeout=120) as client:
        health = client.get("/health").json()
        print(f"Server: {health}\n")
        for i, (question, purpose) in enumerate(QUESTIONS, start=1):
            body = {"question": question}
            if args.no_rerank:
                body["rerank"] = False
            start = time.perf_counter()
            try:
                resp = client.post("/v1/ask", json=body)
                data = resp.json()
                ok = resp.status_code == 200
            except Exception as exc:  # keep going if one question fails
                data, ok = {"error": f"{type(exc).__name__}: {exc}"}, False
            seconds = time.perf_counter() - start
            results.append({"question": question, "purpose": purpose, "ok": ok, "seconds": round(seconds, 1), "response": data})

            if ok:
                sources = data.get("sources", [])
                papers = len({s["pmcid"] for s in sources})
                by_both = sum(1 for s in sources if len(s.get("found_by", [])) == 2)
                kw_only = sum(1 for s in sources if s.get("found_by") == ["bm25"])
                warn = f"  WARNINGS: {data['warnings']}" if data.get("warnings") else ""
                print(f"{i:>2}. {seconds:4.1f}s  {len(sources)} sources / {papers} papers  "
                      f"(both: {by_both}, keyword only: {kw_only})  {question}{warn}")
            else:
                print(f"{i:>2}. FAILED ({data})  {question}")
            out_file.write_text(json.dumps({"run": label, "server": health, "results": results}, indent=2))

    ok_times = [r["seconds"] for r in results if r["ok"]]
    print(f"\n{sum(r['ok'] for r in results)}/{len(results)} answered; "
          f"average {sum(ok_times) / max(1, len(ok_times)):.1f}s. Saved to {out_file}")


if __name__ == "__main__":
    main()
