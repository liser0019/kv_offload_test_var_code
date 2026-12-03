#!/usr/bin/env bash
set -eo pipefail

if (( $# < 4 || $# > 5 )) || [[ $1 != off && $1 != on ]] || [[ ${5:-} != "" && ${5:-} != --layer-prefetch ]]; then
    echo "Usage: $0 {off|on} RUNBOOK_DIR PHYSICAL_DEVICE_LIST FULL_OR_REDUCED_MODEL [--layer-prefetch]" >&2
    exit 2
fi
mode=$1
layer_prefetch=false
if [[ ${5:-} == --layer-prefetch ]]; then
    if [[ $mode != on ]]; then
        echo "--layer-prefetch requires Offload=on" >&2
        exit 2
    fi
    layer_prefetch=true
fi
runbook=$(cd -- "$2" && pwd)
devices=$3
model=$4
source_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ ! $devices =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Expected comma-separated physical device IDs" >&2
    exit 2
fi
IFS=, read -r -a cards <<< "$devices"
if [[ $(printf '%s\n' "${cards[@]}" | sort -nu | wc -l) -ne ${#cards[@]} ]]; then
    echo "Device IDs must be distinct" >&2
    exit 2
fi

source "$runbook/mf_clean/pd/env.sh"
# The rebuilt MemFabric handles Host registration for the real shared pool.
unset LD_PRELOAD
export ASCEND_RT_VISIBLE_DEVICES="$devices" VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$source_root${PYTHONPATH:+:$PYTHONPATH}"
# This benchmark uses one host. Match the rendezvous and Gloo address family.
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo

mtp_tokens=${MTP_TOKENS:-3}
case "$mtp_tokens" in
    0|1) capacity=4096 ;;
    3) capacity=8192 ;;
    7) capacity=16384 ;;
    *) echo "MTP_TOKENS must be 0, 1, 3, or 7" >&2; exit 2 ;;
esac
capacity=${SPARSE_CAPACITY:-$capacity}
max_sequences=${MAX_NUM_SEQS:-4}

config=$("$ENV_ROOT/bin/python" -S - "${KV_PORT:-18300}" "${SYNTHETIC_KV_SEED:-2026}" <<'PY'
import json
import sys

port, seed = map(int, sys.argv[1:])
print(json.dumps({
    "kv_connector": "AscendDecodeBenchConnector",
    "kv_connector_module_path":
        "vllm_ascend.distributed.kv_transfer.kv_p2p.ascend_decode_bench_connector",
    "kv_role": "kv_consumer",
    "kv_port": port,
    "kv_connector_extra_config": {"synthetic_seed": seed, "memfabric_transfer_protocol": "device_urma"},
}))
PY
)
additional=$("$ENV_ROOT/bin/python" -S - "$mode" "${HOST_POOL_GB:-8}" "${A5_POOL_PORT_BASE:-18500}" "$capacity" "$layer_prefetch" <<'PY'
import json
import sys

mode, host_gb, port, capacity, layer_prefetch = sys.argv[1:]
print(json.dumps({"sparse_kv_offload_config": {
    "enabled": mode == "on",
    "keep_device_kv_cache": False,
    "a5_host_pool_scope": "tp_shared" if mode == "on" else "rank_local",
    "a5_shared_pool_port_base": int(port),
    "dram_size_per_dp_GB": int(host_gb),
    "topk_buffer_size": int(capacity),
    "use_fused_overlap": False,
    "enable_layer_prefetch": layer_prefetch == "true",
}}))
PY
)

execution=()
speculation=()
if (( mtp_tokens > 0 )); then
    speculation=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp_tokens}")
fi
case "${DECODE_EXECUTION:-graph}" in
    graph)
        export VLLM_USE_BREAKABLE_CUDAGRAPH=0
        graph_config=$("$ENV_ROOT/bin/python" -S - "$mtp_tokens" "$max_sequences" <<'PY'
import json
import sys

mtp_tokens, max_sequences = map(int, sys.argv[1:])
width = mtp_tokens + 1
sizes = []
batch = 1
while batch <= max_sequences:
    sizes.append(batch * width)
    batch *= 2
print(json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": sizes},
                 separators=(",", ":")))
PY
)
        execution=(--compilation-config "${DECODE_COMPILATION_CONFIG:-$graph_config}")
        ;;
    eager)
        execution=(--enforce-eager)
        if (( mtp_tokens > 0 )); then
            speculation=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp_tokens,\"enforce_eager\":true}")
        fi
        ;;
    *)
        echo "DECODE_EXECUTION must be graph or eager" >&2
        exit 2
        ;;
esac

exec "$ENV_ROOT/bin/vllm" serve "$model" \
    --host 127.0.0.1 --port "${HTTP_PORT:-18050}" --served-model-name decode-bench \
    --trust-remote-code --quantization ascend --tensor-parallel-size "${#cards[@]}" \
    --max-model-len "${MAX_MODEL_LEN:-4096}" --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-512}" \
    --max-num-seqs "$max_sequences" --block-size 128 --no-enable-prefix-caching \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}" --seed 42 --generation-config vllm \
    "${execution[@]}" "${speculation[@]}" \
    --kv-transfer-config "$config" --additional-config "$additional"
