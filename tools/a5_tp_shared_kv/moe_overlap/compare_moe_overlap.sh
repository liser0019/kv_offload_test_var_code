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
result_root=${RESULT_ROOT:-$PWD}
mkdir -p "$result_root"
case "${1:---overlap}" in
    --overlap) candidate=ours_moe_overlap; label=moe-overlap ;;
    --lru) candidate=ours_serial_no_lru; label=resident-reuse ;;
    *) echo "Usage: $0 [--overlap|--lru]" >&2; exit 2 ;;
esac
RESULT_DIR=$(mktemp -d "$result_root/$label.XXXXXX")
export RESULT_DIR
printf 'Decode results in %s\n' "$RESULT_DIR"

for stage in ours_serial "$candidate"; do
    /usr/bin/bash "$PWD/run.sh" "$stage" --print-config > "$RESULT_DIR/$stage.config.json"
    /usr/bin/bash "$PWD/run.sh" "$stage"
done
python3 "$PWD/compare.py" "$RESULT_DIR" ours_serial "$candidate" --repeats "$REPEATS" | tee "$RESULT_DIR/comparison.json"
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
    for key in ("repeat_first_difference", "reference_first_difference"):
        if any(index is not None for values in metrics[key].values() for index in values):
            raise SystemExit(f"{stage}: token output differs. See comparison.json.")
PY
