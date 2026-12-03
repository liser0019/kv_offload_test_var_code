# SPDX-License-Identifier: Apache-2.0
"""Time output tokens emitted after all requests have started decoding."""

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import threading
import time
from pathlib import Path

import requests


def decode_counters(url):
    names = ("num_preemptions", "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens")
    response = requests.get(url.rstrip("/") + "/metrics", timeout=10)
    response.raise_for_status()
    counters = {}
    for name in names:
        samples = re.findall(rf"^vllm:{name}_total(?:\{{[^\n]*?\}})? ([\d.eE+-]+)$",
                             response.text, re.MULTILINE)
        if samples:
            counters[name] = sum(map(float, samples))
    return counters


def completion(url, prompt, output_tokens, due, timeout):
    payload = {
        "model": "decode-bench",
        "prompt": prompt,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "detokenize": False,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    due.wait()
    started = time.monotonic()
    usage = None
    finish = None
    chunks = []
    ids = []
    with requests.post(
        url, json=payload, stream=True, timeout=(10, timeout), headers={"Accept-Encoding": "identity"}
    ) as response:
        response.raise_for_status()
        for data in response.iter_lines(chunk_size=None):
            if data == b"data: [DONE]":
                break
            if not data.startswith(b"data: "):
                continue
            stamp = time.monotonic()
            event = json.loads(data[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("token_ids") or []
                if delta:
                    ids.extend(delta)
                    chunks.append((stamp, len(delta)))
        else:
            raise RuntimeError("Incomplete completion stream")
    if not usage or usage["completion_tokens"] != output_tokens or usage["prompt_tokens"] != len(prompt):
        raise RuntimeError(f"Unexpected usage {usage}")
    if len(ids) != output_tokens or finish != "length":
        raise RuntimeError(f"Unexpected stream tokens or finish reason {len(ids)} {finish}")
    return {
        "started_s": started,
        "first_token_s": chunks[0][0],
        "last_token_s": chunks[-1][0],
        "request_wall_seconds": chunks[-1][0] - started,
        "chunks": chunks,
        "tokens_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    }


def measure_wave(args, batch, wave):
    rng = random.Random(args.seed + wave)
    prompts = [[rng.randrange(1000, 12000) for _ in range(args.prompt_tokens)] for _ in range(batch)]
    due = threading.Barrier(batch)
    before = decode_counters(args.url)
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
        calls = [
            pool.submit(completion, args.url.rstrip("/") + "/v1/completions", prompt, args.output_tokens,
                        due, args.timeout)
            for prompt in prompts
        ]
        outputs = [call.result() for call in calls]
    after = decode_counters(args.url)
    counter_deltas = {name: after[name] - before[name] for name in before.keys() & after.keys()}
    if counter_deltas.get("num_preemptions", 0) != 0:
        raise RuntimeError(f"Server recorded preemption during batch {batch}")
    starts = []
    for output in outputs:
        count = 0
        for stamp, tokens in output["chunks"]:
            count += tokens
            if count >= args.trim_tokens:
                starts.append(stamp)
                break
    begin = max(starts)
    end = min(output["last_token_s"] for output in outputs)
    if end <= begin:
        raise RuntimeError(f"No common decode window for batch {batch}")
    decode_tokens = sum(tokens for output in outputs for stamp, tokens in output["chunks"] if begin < stamp <= end)
    return {
        "batch": batch,
        "wave": wave,
        "window_seconds": end - begin,
        "decode_tokens": decode_tokens,
        "decode_tps": decode_tokens / (end - begin),
        "counter_deltas": counter_deltas,
        "requests": outputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18050")
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, default=32768)
    parser.add_argument("--trim-tokens", type=int, default=8)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.prompt_tokens > 1 and 1 <= args.trim_tokens < args.output_tokens
            and min(args.batches) > 0 and args.repeat > 0 and args.warmup >= 0):
        parser.error("Invalid prompt, output, trim, batch, or repeat counts")

    def write_output(results):
        args.output.write_text(json.dumps({
            "kind": "synthetic_prefill_decode_window",
            "prompt_tokens": args.prompt_tokens,
            "output_tokens": args.output_tokens,
            "trim_tokens": args.trim_tokens,
            "seed": args.seed,
            "waves": results,
        }, indent=2) + "\n")

    waves = []
    for batch in args.batches:
        for wave in range(-args.warmup, args.repeat):
            result = measure_wave(args, batch, wave)
            if wave >= 0:
                waves.append(result)
                write_output(waves)
                print(f"batch={batch} wave={wave} decode_tps={result['decode_tps']:.3f}", flush=True)
    write_output(waves)


if __name__ == "__main__":
    main()
