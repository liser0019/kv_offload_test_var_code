#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"

export ORDERED_BUILD_ROOT=${ORDERED_BUILD_ROOT:-$PWD}
export DECODE_DP=${DECODE_DP:-2}
export GLOBAL_BATCH=${GLOBAL_BATCH:-4}
export PROMPT_POOL_SIZE=${PROMPT_POOL_SIZE:-2}
export INPUT_LENGTH=${INPUT_LENGTH:-8192}
export FIRST_SAMPLE=${FIRST_SAMPLE:-60}
export OUTPUT_TOKENS=${OUTPUT_TOKENS:-256}
export REPEATS=${REPEATS:-3}
case "${1:---matched}" in
    --matched) serial=ours_serial_split; candidate=ours_moe_overlap ;;
    --full-transfer|--overlap) serial=ours_serial; candidate=ours_moe_overlap ;;
    --lru) serial=ours_serial; candidate=ours_serial_no_lru ;;
    *) echo "Usage: $0 [--matched|--full-transfer|--lru]" >&2; exit 2 ;;
esac
result_root=${RESULT_ROOT:-$PWD}
mkdir -p "$result_root"
RESULT_DIR=$(mktemp -d "$result_root/moe-overlap.XXXXXX")
export RESULT_DIR
printf 'Decode results in %s\n' "$RESULT_DIR"

for stage in "$serial" "$candidate"; do
    /usr/bin/bash "$PWD/run.sh" "$stage" --print-config > "$RESULT_DIR/$stage.config.json"
    /usr/bin/bash "$PWD/run.sh" "$stage"
done
python3 "$PWD/compare.py" "$RESULT_DIR" "$serial" "$candidate" --repeats "$REPEATS" | tee "$RESULT_DIR/comparison.json"
python3 - "$RESULT_DIR" <<'PY'
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = json.loads((root / "comparison.json").read_text())
for stage, metrics in summary.items():
    log = (root / f"{stage}.service.log").read_text()
    if any(marker not in log for marker in ("Replaying aclgraph", "Replaying merged draft ACLGraph")):
        raise SystemExit(f"{stage}: missing target or draft graph replay")
    captured_prefetch = bool(re.search(r"Captured cross-layer KV prefetch:.*history_copies=[1-9]\d*", log))
    if captured_prefetch != (stage == "ours_moe_overlap"):
        raise SystemExit(f"{stage}: unexpected cross-layer prefetch during capture")
    captured_serial = bool(re.search(r"Captured cross-layer KV prefetch:.*serial_partitioned_copies=[1-9]\d*", log))
    if captured_serial != (stage == "ours_serial_split"):
        raise SystemExit(f"{stage}: unexpected serial history/tail copies during capture")
    for key in ("repeat_first_difference", "reference_first_difference"):
        if any(index is not None for values in metrics[key].values() for index in values):
            raise SystemExit(f"{stage}: token output differs. See comparison.json.")
PY
