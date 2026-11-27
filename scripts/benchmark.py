"""Load-test a running vLLM endpoint: time to first token, latency and token throughput.

Run it against your own deployment; no numbers are bundled with the repo.
    python scripts/benchmark.py --base-url http://<host>:8000/v1 --model chat-model \
        --concurrency 1 4 8 --requests 32 --out results.csv
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from llm_client import GenerationConfig, VLLMClient  # noqa: E402

PROMPT = "Explain in three sentences how a Kubernetes operator reconciles a custom resource."


def one_request(base_url: str, model: str, max_tokens: int) -> dict:
    client = VLLMClient(base_url)
    start = time.perf_counter()
    first, chunks = None, 0
    for _ in client.stream_chat(model, [{"role": "user", "content": PROMPT}],
                                GenerationConfig(temperature=0.0, max_tokens=max_tokens)):
        first = first or time.perf_counter() - start
        chunks += 1
    client.close()
    return {"ttft": first or float("nan"), "latency": time.perf_counter() - start, "chunks": chunks}


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="chat-model")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="benchmark.csv")
    args = ap.parse_args()

    rows = []
    for c in args.concurrency:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as pool:
            results = list(pool.map(lambda _: one_request(args.base_url, args.model, args.max_tokens),
                                    range(args.requests)))
        wall = time.perf_counter() - t0
        ttft = [r["ttft"] for r in results]
        lat = [r["latency"] for r in results]
        row = {
            "concurrency": c,
            "requests": args.requests,
            "ttft_p50_s": round(statistics.median(ttft), 3),
            "ttft_p95_s": round(pct(ttft, 0.95), 3),
            "latency_p50_s": round(statistics.median(lat), 3),
            "latency_p95_s": round(pct(lat, 0.95), 3),
            # streamed chunks are close to, not exactly, one token each
            "chunks_per_s": round(sum(r["chunks"] for r in results) / wall, 1),
        }
        rows.append(row)
        print(row)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
