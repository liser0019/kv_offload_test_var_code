"""Recover timing after the peer client reports only a second-token reference mismatch."""

import argparse
import json
from pathlib import Path
import runpy
import sys


def main():
    # Pass all client arguments through unchanged. The first four are
    # decode, input IDs, snapshots and the requested result path.
    client, role, ids, snapshots, destination, *options = sys.argv[1:]
    output = Path(destination)
    invalid = output.with_suffix(".invalid.json")
    if role != "decode" or output.exists() or invalid.exists():
        raise SystemExit("Prefix audit requires a fresh decode result path")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    args, _ = parser.parse_known_args(options)
    sys.argv = [client, role, ids, snapshots, destination, *options]
    try:
        runpy.run_path(client, run_name="__main__")
    except SystemExit as error:
        if not invalid.is_file():
            raise
        rejected = json.loads(invalid.read_text())
        rows = rejected["requests"]
        if (
            not rejected["prefix_mismatches"]
            or len(rows) != args.batch
            or any(
                not row["first_token_from_prefill"]
                or len(row["token_ids"]) != args.output_tokens
                or row["token_ids"][:1] != row["reference_ids"][:1]
                for row in rows
            )
        ):
            raise
        measure = runpy.run_path(client)["measure"]
        summary = measure(rows)
        summary["prefill_second_token_mismatches"] = [
            row["request_index"] for row in rows if row["token_ids"][:2] != row["reference_ids"]
        ]
        if not summary["prefill_second_token_mismatches"]:
            raise
        with output.open("x") as stream:
            json.dump({"summary": summary, "requests": rows}, stream)
        print(f"{error}. Timing kept with the second-token mismatch recorded.")
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
