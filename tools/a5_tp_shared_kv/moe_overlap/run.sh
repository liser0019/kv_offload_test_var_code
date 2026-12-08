#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
run=$PWD
stage=${1:?Select a benchmark mode}
config_only=${2:-}
if [[ -n $config_only && $config_only != --print-config ]]; then exit 2; fi
base=${PD_RUNTIME_ROOT:-}
built=${ORDERED_BUILD_ROOT:-$run}
model=${MODEL:-}
ids=${INPUT_IDS:-}
length=${INPUT_LENGTH:-8192}
output_tokens=${OUTPUT_TOKENS:-256}
output_headroom=$((output_tokens + 128 > 1024 ? output_tokens + 128 : 1024))
max_model_len=${MAX_MODEL_LEN:-$((length + output_headroom))}
if (( output_tokens < 17 || max_model_len < length + output_tokens )); then
    echo "Need at least 17 output tokens and MAX_MODEL_LEN >= INPUT_LENGTH + OUTPUT_TOKENS" >&2
    exit 2
fi
batch=${GLOBAL_BATCH:-4}
dp=${DECODE_DP:-2}
local_batch=$(( (batch + dp - 1) / dp ))
result=${RESULT_DIR:-"$run/results"}
snapshots=${SNAPSHOT_DIR:-"$run/snapshots"}
peer=${PEER_DIR:-"$run/peer"}
source_root=${SOURCE_DIR:-"$(cd -- "$run/../../.." && pwd)"}

case "$stage" in
    ours_serial) prefetch=false; serial=false; reuse=true ;;
    ours_serial_no_lru) prefetch=false; serial=false; reuse=false ;;
    ours_serial_split) prefetch=true; serial=true; reuse=true ;;
    ours_moe_overlap) prefetch=true; serial=false; reuse=true ;;
    *) echo "Expected ours_serial, ours_serial_no_lru, ours_serial_split or ours_moe_overlap" >&2; exit 2 ;;
esac
tp=1
max_scheduled=$(( local_batch * 4 ))
graph=$(python3 -S -c 'import json,sys; n=int(sys.argv[1]); print(json.dumps({"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[i*4 for i in range(1,n+1)]}))' "$local_batch")
config=$(python3 -S - "$snapshots" "$prefetch" "$serial" "$reuse" "${HOST_GIB:-8}" <<'PY'
import json
import sys

path, prefetch, serial, reuse, host_gib = sys.argv[1:]
print(json.dumps({
    "kv_connector": "PrefixSnapshotConnector",
    "kv_connector_module_path": "integration.prefix_snapshot",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {
        "snapshot_dir": path, "memfabric_transfer_protocol": "device_urma",
    },
}))
print(json.dumps({
    "enable_sparse_li_c8": True,
    "enable_ordered_quant_lightning_indexer": True,
    "enable_sparse_sfa_c8": False,
    "enable_fused_mc2": 0,
    "sparse_kv_offload_config": {
        "enabled": True,
        "keep_device_kv_cache": False,
        "a5_host_pool_scope": "rank_local",
        "a5_host_pool_pages": "ordinary",
        "topk_buffer_size": 8192,
        "dram_size_per_dp_GB": int(host_gib),
        "use_fused_overlap": False,
        "enable_layer_prefetch": prefetch == "true",
        "reuse_resident_kv": reuse == "true",
        "serialize_layer_prefetch": serial == "true",
        "enable_early_plan_transfer": False,
        "enable_plan_request_miss_counts": True,
        "enable_sorted_tail_transfer": False,
        "enable_ordered_plan_input": True,
        "enable_decode_metadata_reuse": True,
        "plan_owner_transfer_aiv_blocks": 64,
    },
}))
PY
)
mapfile -t configs <<< "$config"
if [[ $config_only == --print-config ]]; then
    printf '%s\n' "${configs[1]}"
    exit 0
fi

lease_devices=${ASCEND_RT_VISIBLE_DEVICES:?Require an NPU lease}
: "${base:?Set PD_RUNTIME_ROOT to the vLLM and MemFabric runtime directory}"
: "${model:?Set MODEL to the GLM-5.2 checkpoint directory}"
: "${ids:?Set INPUT_IDS to the saved token IDs directory}"
source "${CANN_ENV:-/usr/local/Ascend/cann-9.2.1/set_env.sh}"
export ASCEND_RT_VISIBLE_DEVICES="$lease_devices"
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1
export PATH="$base/env/bin:$PATH"
export PYTHONPATH="$peer:$source_root:$base/vllm028:$base/mf_clean/overlay:$base/mf_clean/local/site${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$built/vendor/vendors/qli_replay_transformer:$base/ascend028/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export LD_LIBRARY_PATH="$base/mf_clean/local/site/memfabric_hybrid/lib:${LD_LIBRARY_PATH:-}"
unset LD_PRELOAD
export MF_PD_MODEL_OVERRIDE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HCCL_OP_EXPANSION_MODE=CCU_MS HCCL_CONNECT_TIMEOUT=120 HCCL_BUFFSIZE=512
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TASK_QUEUE_ENABLE=1
expert=()
if (( dp * tp > 1 )); then expert=(--enable-expert-parallel); fi
parallel_ports=()
free_port() {
    python3 -S -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'
}
if (( dp > 1 )); then parallel_ports=(--data-parallel-rpc-port "$(free_port)" --api-server-count 1); fi
IFS=, read -ra visible_cards <<< "$ASCEND_RT_VISIBLE_DEVICES"
if (( ${#visible_cards[@]} != dp * tp )); then
    echo "Expected $((dp * tp)) lease cards, received [$ASCEND_RT_VISIBLE_DEVICES]" >&2
    exit 2
fi
port=$(free_port)
mkdir -p "$result"

server=
cleanup() {
    if [[ -n $server ]] && kill -0 -- "-$server" 2>/dev/null; then
        kill -TERM -- "-$server" 2>/dev/null || true
        for ((i=0; i<12; i++)); do
            kill -0 -- "-$server" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
}
trap cleanup EXIT
echo "stage=$stage devices=$ASCEND_RT_VISIBLE_DEVICES batch=$batch length=$length DP=$dp TP=$tp"
setsid vllm serve "$model" --host 127.0.0.1 --port "$port" --served-model-name glm-kv \
    --trust-remote-code --quantization ascend --seed 42 --generation-config vllm \
    --tensor-parallel-size "$tp" --data-parallel-size "$dp" --data-parallel-size-local "$dp" \
    --block-size 128 --max-model-len "$max_model_len" --gpu-memory-utilization "${GPU_UTIL:-0.72}" \
    --no-enable-prefix-caching --max-num-seqs "$local_batch" --max-num-batched-tokens "$max_scheduled" \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --kv-transfer-config "${configs[0]}" --additional-config "${configs[1]}" \
    --compilation-config "$graph" "${expert[@]}" "${parallel_ports[@]}" > "$result/$stage.service.log" 2>&1 &
server=$!
for ((i=0;i<240;i++)); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
    if ! kill -0 "$server" 2>/dev/null; then tail -40 "$result/$stage.service.log"; exit 10; fi
    sleep 3
done
curl -fsS --max-time 4 "http://127.0.0.1:$port/health" >/dev/null
client=(python3 "$peer/deploy/snapshot_bench.py")
if [[ ${ALLOW_PREFILL_SECOND_TOKEN_MISMATCH:-0} == 1 ]]; then
    client=(python3 "$run/prefix_audit.py" "$peer/deploy/snapshot_bench.py")
fi
opts=("$ids" "$snapshots" --first "${FIRST_SAMPLE:-60}" --length "$length" --batch "$batch"
      --url "http://127.0.0.1:$port" --dp-size "$dp" --timeout 500 --prompt-pool-size "${PROMPT_POOL_SIZE:-2}")
for round in warmup $(seq "${REPEATS:-3}"); do
    "${client[@]}" decode "${opts[@]}" "$result/$stage.$round.json" --output-tokens "$output_tokens"
done
grep -E 'Replaying (aclgraph|merged draft ACLGraph)|SparseKVPlanLru|Captured cross-layer KV prefetch' \
    "$result/$stage.service.log" || true
