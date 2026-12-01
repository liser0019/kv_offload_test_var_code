#!/usr/bin/env python3
"""Run deterministic completion waves against an already running P/D proxy."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def make_payload(request_id: str, max_tokens: int) -> dict:
    # Unique prefixes prevent prefix-cache hits from dominating the comparison.
    prompt = f"Benchmark request {request_id}. Explain what a cache does. " * 12
    return {
        "model": "pd-smoke",
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": False,
    }


def request_one(url: str, request_id: str, max_tokens: int, timeout: float) -> dict:
    started = time.perf_counter()
    try:
        response = requests.post(url, json=make_payload(request_id, max_tokens), timeout=(5, timeout))
        latency = time.perf_counter() - started
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        return {
            "request_id": request_id,
            "ok": True,
            "latency_s": latency,
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
            "text": body["choices"][0]["text"],
        }
    except Exception as error:  # noqa: BLE001 - preserve every failed request in evidence
        return {
            "request_id": request_id,
            "ok": False,
            "latency_s": time.perf_counter() - started,
            "output_tokens": 0,
            "total_tokens": 0,
            "error": repr(error),
        }


def run_wave(url: str, concurrency: int, wave: int, max_tokens: int, timeout: float) -> dict:
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(request_one, url, f"c{concurrency}-w{wave}-r{rank}", max_tokens, timeout)
            for rank in range(concurrency)
        ]
        requests_result = [future.result() for future in as_completed(futures)]
    elapsed = time.perf_counter() - started
    successful = [result for result in requests_result if result["ok"]]
    return {
        "concurrency": concurrency,
        "wave": wave,
        "elapsed_s": elapsed,
        "request_count": concurrency,
        "success_count": len(successful),
        "output_tokens": sum(result["output_tokens"] for result in successful),
        "total_tokens": sum(result["total_tokens"] for result in successful),
        "requests": requests_result,
    }


def summarize(waves: list[dict]) -> dict:
    summary = {}
    for concurrency in sorted({wave["concurrency"] for wave in waves}):
        selected = [wave for wave in waves if wave["concurrency"] == concurrency]
        requests_result = [request for wave in selected for request in wave["requests"]]
        successful = [request for request in requests_result if request["ok"]]
        latencies = [request["latency_s"] for request in successful]
        wall_s = sum(wave["elapsed_s"] for wave in selected)
        output_tokens = sum(wave["output_tokens"] for wave in selected)
        total_tokens = sum(wave["total_tokens"] for wave in selected)
        summary[str(concurrency)] = {
            "waves": len(selected),
            "requests": len(requests_result),
            "successes": len(successful),
            "failures": len(requests_result) - len(successful),
            "latency_p50_s": statistics.median(latencies) if latencies else None,
            "latency_p95_s": percentile(latencies, 0.95) if latencies else None,
            "output_tokens_per_s": output_tokens / wall_s if wall_s else 0.0,
            "total_tokens_per_s": total_tokens / wall_s if wall_s else 0.0,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    completion_url = args.proxy_url.rstrip("/") + "/v1/completions"

    for warmup in range(2):
        result = request_one(completion_url, f"warmup-{warmup}", args.max_tokens, args.timeout)
        if not result["ok"]:
            raise RuntimeError(f"warmup request failed: {result}")

    waves = []
    for concurrency in (1, 4, 8):
        for wave in range(3):
            result = run_wave(completion_url, concurrency, wave, args.max_tokens, args.timeout)
            waves.append(result)
            print(
                f"concurrency={concurrency} wave={wave + 1}/3 "
                f"success={result['success_count']}/{result['request_count']} "
                f"elapsed={result['elapsed_s']:.3f}s",
                flush=True,
            )

    summary = summarize(waves)
    failures = sum(item["failures"] for item in summary.values())
    payload = {"completion_url": completion_url, "summary": summary, "waves": waves}
    (args.output / "benchmark.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    with (args.output / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "concurrency",
                "wave",
                "request_id",
                "ok",
                "latency_s",
                "output_tokens",
                "total_tokens",
                "error",
            ),
        )
        writer.writeheader()
        for wave in waves:
            for request in wave["requests"]:
                writer.writerow(
                    {
                        "concurrency": wave["concurrency"],
                        "wave": wave["wave"],
                        **{key: request.get(key, "") for key in writer.fieldnames[2:]},
                    }
                )

    print(json.dumps(summary, indent=2), flush=True)
    if failures:
        raise SystemExit(f"{failures} benchmark requests failed")


if __name__ == "__main__":
    main()
