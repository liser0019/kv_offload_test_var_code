"""Check the completed snapshot benchmark arms and compare token IDs and rates."""
import argparse
import json
import os
from pathlib import Path
from statistics import median


def first_difference(a: list[int], b: list[int]) -> int | None:
    for number, (left, right) in enumerate(zip(a, b, strict=True), start=1):
        if left != right:
            return number
    return None


def read_arm(root: Path, arm: str, repeats: int):
    runs = [json.loads((root / f"{arm}.{i}.json").read_text()) for i in range(1, repeats + 1)]
    recorded = {}
    for run in runs:
        for request in run["requests"]:
            key = (request["request_index"], request["snapshot"])
            tokens = request["token_ids"]
            if tokens[:1] != request["reference_ids"][:1] or (
                os.getenv("ALLOW_PREFILL_SECOND_TOKEN_MISMATCH") != "1"
                and tokens[:2] != request["reference_ids"]
            ):
                raise ValueError(f"{arm} failed the Prefill handoff for {key}")
            if not request["first_token_from_prefill"]:
                raise ValueError(f"{arm} did not hand off the first token")
            recorded.setdefault(key, []).append(tokens)
    if any(len(tokens) != len(runs) for tokens in recorded.values()):
        raise ValueError(f"{arm} ran different inputs across repeats")
    summary = {
        "prefill_second_token_mismatches": [run["summary"].get("prefill_second_token_mismatches", []) for run in runs],
        "tps": [run["summary"]["total_output_tps"] for run in runs],
        "tpot_ms": [run["summary"]["mean_tpot_ms"] for run in runs],
        "repeat_first_difference": {
            str(key[0]): [first_difference(samples[0], sample) for sample in samples[1:]]
            for key, samples in recorded.items()
        },
    }
    summary.update(tps_median=median(summary["tps"]), tpot_ms_median=median(summary["tpot_ms"]))
    return summary, recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("arms", nargs="+", help="First arm is the token-ID reference")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = {}
    reference = None
    for arm in args.arms:
        summary, outputs = read_arm(args.results, arm, args.repeats)
        if reference is None:
            reference = outputs
        if outputs.keys() != reference.keys():
            raise ValueError(f"{arm} used different inputs than {args.arms[0]}")
        summary["reference_first_difference"] = {
            str(key[0]): [first_difference(a, b) for a, b in zip(reference[key], samples, strict=True)]
            for key, samples in outputs.items()
        }
        report[arm] = summary
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
