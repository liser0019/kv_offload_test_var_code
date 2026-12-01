#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 {rootinfo|prefill|decode} RUNBOOK_DIR DEVICE_LIST [ROOTINFO_OUTPUT]" >&2
    exit 2
fi

action=$1
runbook=$(cd -- "$2" && pwd)
devices=$3
if [[ ! $devices =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Expected comma-separated physical device IDs" >&2
    exit 2
fi
IFS=, read -r -a cards <<< "$devices"
if [[ $(printf '%s\n' "${cards[@]}" | sort -nu | wc -l) -ne ${#cards[@]} ]]; then
    echo "Device IDs must be distinct" >&2
    exit 2
fi

make_rootinfo() {
    local output=$1 device_dir path card
    device_dir=$(mktemp -d)
    for card in "${cards[@]}"; do
        path="$device_dir/$card.json"
        "$runbook/env/bin/python" "$runbook/mf_clean/scripts/gen_rootinfo_from_dcmi.py" \
            "$card" "$path" --topo "$runbook/mf_clean/runtime/rootinfo/atlas_950_superpod.json" >&2
    done
    "$runbook/env/bin/python" - "$device_dir" "$output" <<'PY'
import json
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
entries = [json.loads(path.read_text()) for path in sorted(source.glob("*.json"))]
topology = entries[0]["topo_file_path"]
assert all(entry["topo_file_path"] == topology for entry in entries)
records = [record for entry in entries for record in entry["rank_list"]]
combined = dict(entries[0], rank_list=records, rank_count=len(records))
output.write_text(json.dumps(combined, separators=(",", ":")) + "\n")
for path in source.glob("*.json"):
    path.unlink()
source.rmdir()
PY
}

if [[ $action == rootinfo ]]; then
    make_rootinfo "${4:?set ROOTINFO_OUTPUT}"
    exit
fi
if [[ $# != 3 || ( $action != prefill && $action != decode ) ]]; then
    echo "Expected prefill or decode and a device list" >&2
    exit 2
fi

source "$runbook/mf_clean/pd/env.sh"

# This MemFabric build handles rootinfo and registers pinned allocations itself.
# The old flag shim would also strip PINNED from the shared mmap allocations.
IFS=' :' read -r -a preload <<< "${LD_PRELOAD:-}"
remaining_preloads=()
for library in "${preload[@]}"; do
    case "${library##*/}" in
        libacl_host_register_compat.so|librootinfo_redirect.so) ;;
        *) remaining_preloads+=("$library") ;;
    esac
done
unset LD_PRELOAD
if (( ${#remaining_preloads[@]} )); then
    export LD_PRELOAD="$(IFS=:; printf '%s' "${remaining_preloads[*]}")"
fi
if [[ -z ${MF_ROOTINFO_OVERRIDE:-} ]]; then
    MF_ROOTINFO_OVERRIDE=$(mktemp --suffix=.json)
    make_rootinfo "$MF_ROOTINFO_OVERRIDE"
fi
export MF_ROOTINFO_OVERRIDE ASCEND_RT_VISIBLE_DEVICES="$devices"

"$ENV_ROOT/bin/python" - <<'PY'
from memfabric_hybrid import offload

assert hasattr(offload, "OFFLOAD_FLAG_ACL_SHARED_HOST"), "Load the rebuilt MemFabric package"
import vllm_ascend.ascend_config as config

assert "a5_host_pool_scope" in config.SparseKVOffloadConfig.__annotations__, config.__file__
PY

kv_port=${KV_PORT:-18300}
if [[ $action == prefill ]]; then
    role=kv_producer
    http_port=${HTTP_PORT:-18100}
else
    role=kv_consumer
    http_port=${HTTP_PORT:-18200}
fi
connector=$("$ENV_ROOT/bin/python" -S - "$role" "$kv_port" <<'PY'
import json, sys

role, port = sys.argv[1:]
print(json.dumps({
    "kv_connector": "SfaRemoteD2HConnector",
    "kv_connector_module_path": "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector",
    "kv_role": role,
    "engine_id": f"pd-smoke-{role}",
    "kv_port": int(port),
    "kv_connector_extra_config": {
        "transfer_backend": "memfabric",
        "use_layerwise": True,
        "memfabric_transfer_protocol": "device_urma",
    },
}))
PY
)
decode_args=()
if [[ $action == decode ]]; then
    config=$("$ENV_ROOT/bin/python" -S - "${A5_POOL_SCOPE:-tp_shared}" "${A5_POOL_PORT_BASE:-18500}" <<'PY'
import json, sys

scope, port = sys.argv[1:]
print(json.dumps({"sparse_kv_offload_config": {
    "enabled": True,
    "a5_host_pool_scope": scope,
    "a5_shared_pool_port_base": int(port),
    "dram_size_per_dp_GB": 1,
    "topk_buffer_size": 8192,
    "keep_device_kv_cache": False,
    "use_fused_overlap": False,
}}))
PY
)
    decode_args=(--additional-config "$config")
fi

exec "$ENV_ROOT/bin/vllm" serve "${MODEL_PATH:-$MODEL}" \
    --host 127.0.0.1 --port "$http_port" --served-model-name pd-smoke \
    --trust-remote-code --quantization ascend --tensor-parallel-size "${#cards[@]}" \
    --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 1 --block-size 128 \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.60}" --seed 42 --generation-config vllm --enforce-eager \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
    --kv-transfer-config "$connector" "${decode_args[@]}"
