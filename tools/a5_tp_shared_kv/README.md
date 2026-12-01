# A5 TP-shared KV Host Pool Tools

These scripts exercise the Atlas A5 `tp_shared` sparse-KV Host pool against a
GLM-5.2 P/D runbook. The runtime implementation is in
`vllm_ascend/distributed/kv_transfer/sparse_kv_offload`.

The runbook must provide `env/bin/python`, `env/bin/vllm`, `ascend028`, the
reduced 5-layer model, and a MemFabric build that exports
`OFFLOAD_FLAG_ACL_SHARED_HOST` and `get_dva` through `offload`.

## Run one private or shared decode worker

```bash
GPU_MEMORY_UTILIZATION=0.35 \
  tools/a5_tp_shared_kv/start-a5-pd.sh decode \
  /path/to/runbook 5,7

GPU_MEMORY_UTILIZATION=0.35 \
  tools/a5_tp_shared_kv/start-a5-pd.sh prefill \
  /path/to/runbook 4,6
```

Set `A5_POOL_SCOPE=rank_local` to use one Host pool per TP rank. The default is
`tp_shared`. Set `A5_POOL_PORT_BASE` when the default local MemFabric control
port is occupied.

## TP2 benchmark

The benchmark accepts four physical devices in P0,P1,D0,D1 order and compares
shared and private pools at concurrency 1, 4, and 8. It writes JSON and CSV
evidence and stops all child services on exit.

```bash
GPU_MEMORY_UTILIZATION=0.35 \
  tools/a5_tp_shared_kv/run_tp2_benchmark.sh \
  /path/to/runbook 4,6,5,7

BENCHMARK_ORDER=reverse GPU_MEMORY_UTILIZATION=0.35 \
  tools/a5_tp_shared_kv/run_tp2_benchmark.sh \
  /path/to/runbook 4,6,5,7
```

The reduced-model verification completed all requests with no transfer
failures. Its reverse-order run measured shared/private P50 ratios of 1.25 to
1.28 and output-throughput ratios of 0.77 to 0.81. These numbers evaluate the
tools and current synchronization design for that reduced model. Do not use
them as full-model production TPS.
