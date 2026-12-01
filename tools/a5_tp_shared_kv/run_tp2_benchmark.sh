#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 RUNBOOK_DIR DEVICE_LIST" >&2
    exit 2
fi

runbook=$(cd -- "$1" && pwd)
devices=$2
delivery=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
IFS=, read -r -a cards <<< "$devices"
if [[ ${#cards[@]} -ne 4 ]]; then
    echo "Exactly four physical devices are required" >&2
    exit 2
fi

root=$(mktemp -d "${BENCHMARK_OUTPUT_ROOT:-/workspace}/tp2-pool-benchmark.XXXXXX")
mkdir -p "$root/logs"
echo "$root" > /tmp/last-tp2-pool-benchmark

pids=()
stop_tree() {
    local pid=$1 child
    for child in $(pgrep -P "$pid" 2>/dev/null); do
        stop_tree "$child"
    done
    kill -TERM "$pid" 2>/dev/null || true
}
stop_all() {
    local pid
    for pid in "${pids[@]}"; do
        stop_tree "$pid"
    done
    sleep 3
    for pid in "${pids[@]}"; do
        kill -KILL "$pid" 2>/dev/null || true
    done
}
trap stop_all EXIT

wait_url() {
    local url=$1 timeout=$2
    for _ in $(seq 1 "$timeout"); do
        if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

run_mode() {
    local scope=$1 http_p=$2 http_d=$3 kv_port=$4 proxy_port=$5 pool_port=$6
    local mode_log="$root/logs/$scope"
    local p_pid d_pid proxy_pid

    pids=()
    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.35}" HTTP_PORT="$http_p" KV_PORT="$kv_port" \
        nohup bash "$delivery/start-a5-pd.sh" prefill "$runbook" "${cards[0]},${cards[1]}" \
        > "$mode_log-p.log" 2>&1 &
    p_pid=$!
    pids+=("$p_pid")

    GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.35}" HTTP_PORT="$http_d" KV_PORT="$kv_port" \
        A5_POOL_SCOPE="$scope" A5_POOL_PORT_BASE="$pool_port" \
        nohup bash "$delivery/start-a5-pd.sh" decode "$runbook" "${cards[2]},${cards[3]}" \
        > "$mode_log-d.log" 2>&1 &
    d_pid=$!
    pids+=("$d_pid")

    if ! wait_url "http://127.0.0.1:${http_p}/health" 900; then
        echo "Prefill did not become healthy for $scope" >&2
        tail -80 "$mode_log-p.log" >&2
        return 1
    fi
    if ! wait_url "http://127.0.0.1:${http_d}/health" 900; then
        echo "Decode did not become healthy for $scope" >&2
        tail -80 "$mode_log-d.log" >&2
        return 1
    fi

    source "$runbook/mf_clean/pd/env.sh"
    nohup "$ENV_ROOT/bin/python" \
        "$runbook/ascend028/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py" \
        --host 127.0.0.1 --port "$proxy_port" --prefiller-hosts 127.0.0.1 \
        --prefiller-ports "$http_p" --decoder-hosts 127.0.0.1 --decoder-ports "$http_d" \
        --max-retries 2 > "$mode_log-proxy.log" 2>&1 &
    proxy_pid=$!
    pids+=("$proxy_pid")
    if ! wait_url "http://127.0.0.1:${proxy_port}/healthcheck" 120; then
        echo "Proxy did not become healthy for $scope" >&2
        tail -80 "$mode_log-proxy.log" >&2
        return 1
    fi

    "$ENV_ROOT/bin/python" "$delivery/benchmark_tp2.py" \
        --proxy-url "http://127.0.0.1:${proxy_port}" --output "$root/$scope"

    grep -ac "MembPull D sent READ_DONE" "$mode_log-d.log" > "$root/$scope-read-done-count.txt" || true
    grep -ac "READ_FAILED" "$mode_log-d.log" > "$root/$scope-read-failed-count.txt" || true
    grep -a "initialized .* Host pool" "$mode_log-d.log" > "$root/$scope-pool-init.log" || true

    stop_all
    pids=()
    sleep 5
}

if [[ ${BENCHMARK_ORDER:-normal} == reverse ]]; then
    run_mode rank_local 18130 18230 18330 18030 18660
    run_mode tp_shared 18140 18240 18340 18040 18670
else
    run_mode tp_shared 18130 18230 18330 18030 18660
    run_mode rank_local 18140 18240 18340 18040 18670
fi

echo "TP2_POOL_BENCHMARK_OK $root"
