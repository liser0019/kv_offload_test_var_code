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

## Decode-only Offload comparison with synthetic KV

Run one Decode instance at a time with the same devices and model. The
synthetic connector allocates every prefix through the real scheduler, fills
the KV pages, then releases the request to Decode. The same seeded prefix is
written to HBM with Offload disabled. With Offload enabled, the main MLA KV is
written to the TP-shared Host pool and the Indexer KV to each rank's HBM.
Normal sparse Plan, Host-to-device KV transfer, attention, and MTP run during
Decode.
The launcher defaults to `FULL_DECODE_ONLY`. Check the service logs for
`Capturing CUDA graphs (decode, FULL)` and `Replaying aclgraph` after requests
start. Set `DECODE_EXECUTION=eager` to reproduce an eager run.

```bash
HTTP_PORT=18050 MAX_MODEL_LEN=4096 MAX_NUM_SEQS=4 \
  bash tools/a5_tp_shared_kv/start-decode-bench.sh \
  off /path/to/runbook 5,6 /path/to/reduced-model

python tools/a5_tp_shared_kv/benchmark_decode.py --prompt-tokens 3072 \
  --output-tokens 32768 --batches 1 4 --output off.json
```

Stop the first service, then repeat the same commands with `on` and
`--output on.json`. For full-model runs, use the same eight cards in both
modes and raise `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, and `HOST_POOL_GB` as
needed. Set `MAX_MODEL_LEN` to accommodate both the prompt and the generated
tokens. The shared pool also needs enough space on the Host and in
`/dev/shm`. Keep the MTP, model, input length, seeds, and HBM settings matched
between runs. Run separate batch-1 context capacity and batch-sweep tests.
For example, an exact 1,048,576-token total window with 32,768 output tokens uses
`MAX_MODEL_LEN=1048576`, `--prompt-tokens 1015808`, and `--output-tokens 32768`.

A full `GLM-5.2-w4a4c8-mxfp4` TP8 run completed `FULL_DECODE_ONLY` capture and
request replay on NPU0-7. The 3,072-token, batch-1 synthetic request generated
32 tokens at 23.266 Decode-window output tokens/s with zero preemption.

The client counts emitted token IDs, including multi-token MTP responses, in
the common window after startup tokens and before the first request finishes.
It checks the requested prompt and output lengths, and records output
fingerprints, preemptions, and MTP counts when the server exposes them. It
reports Decode-window output TPS with synthetic KV. This
excludes real Prefill and P/D transfer, and the synthetic Indexer inputs can
change TopK hit rates and MTP acceptance compared with production traffic.

## A5 cross-layer KV prefetch

With the GLM-5.2 SparseKvPlan path, a shared Indexer group's routed expert down
projection can overlap the next layer's stable historical KV load. For the
benchmark launcher, append `--layer-prefetch` to the existing
`start-decode-bench.sh on` command. For a custom Decode service, set these fields
in its `sparse_kv_offload_config`:

```json
{
  "enable_layer_prefetch": true,
  "layer_prefetch_aiv_blocks": 32
}
```

Rebuild both the A5 operator package and the PyTorch extension from the same
commit. The existing PyTorch full-copy signature is unchanged. The internal
ACLNN Transfer signature changed, so the new extension and operator package
must be installed together.

For a comparison, use the same Offload-on model, input KV, maximum batch,
parallel topology, and non-breakable `FULL_DECODE_ONLY` settings on both runs.
Toggle only `enable_layer_prefetch`. The default is false. After capture, check
`Captured cross-layer KV prefetch` for the MoE path, the number of side-stream
history copies, and the number of shared layers captured with a serial copy.
The initial count of IndexShare edges describes eligible layer pairs. Group
heads and paths without a routed expert down call, such as FusedMC2, load on
the main stream. Compare output token IDs and MTP accepted token counts before
comparing Decode TPS and TPOT. In the device trace, look for the next layer's
`SparseKvTransfer` on a side stream during the routed expert grouped matmul.

On an A5 device, the standalone check for both full and partitioned transfers
can be run from the repository root after loading the freshly installed ops:

```bash
SPARSE_KV_PLAN_NPU_TEST=1 python -m unittest tests.ut.ops.test_sparse_kv_plan
```

### Real KV snapshot A/B

`moe_overlap/compare_moe_overlap.sh` compares `ours_serial_split` and
`ours_moe_overlap` by default. Both issue the same HISTORY and TAIL kernels
with the same core limits on the same MoE edges. The serial control issues
HISTORY immediately before TAIL on the main stream. Pass `--full-transfer`
to compare against the original `ours_serial` full-transfer pipeline.

Both use TP1, DP2+EP2, global batch 4, MTP3, `FULL_DECODE_ONLY`, ordered QLI,
decode metadata reuse, and direct Plan request counts. Group-owner transfer
stays on the main stream in both modes. The default workload is an
8,192-token prompt and 256 output tokens. For 200K/2,048 set
`INPUT_LENGTH=204800 OUTPUT_TOKENS=2048` and use matching Prefill snapshots.
The launcher reserves space for both input and output. For a known
second-token difference against the Prefill reference, set
`ALLOW_PREFILL_SECOND_TOKEN_MISMATCH=1` to keep timing and record the
mismatch. The first-token handoff, output length and cross-arm token
comparison remain required.

Set `PD_RUNTIME_ROOT` to the runtime with `env/`, `vllm028/` and `mf_clean/`.
Set `MODEL`, `INPUT_IDS` and `SNAPSHOT_DIR` to the matching checkpoint, token
IDs and C8 Prefill snapshots. Set `PEER_DIR` to the KV snapshot connector
checkout containing `integration/prefix_snapshot.py` and
`deploy/snapshot_bench.py`. Set `ORDERED_BUILD_ROOT` to the build containing
`vendor/vendors/qli_replay_transformer` and `SOURCE_DIR` to the framework
checkout with the matching compiled Python extension.

```bash
npu-run submit 2 --minutes 25 -- /usr/bin/bash "$PWD/tools/a5_tp_shared_kv/moe_overlap/compare_moe_overlap.sh"
```

The launcher prints the new results directory. `comparison.json` includes the
three samples per arm and their token-ID differences. To inspect options
without a lease, run `bash tools/a5_tp_shared_kv/moe_overlap/run.sh ours_serial --print-config`.

### Serial Decode with and without resident reuse

Pass `--lru` to compare `ours_serial` and `ours_serial_no_lru` on the same
snapshots. Both arms use serial Plan, Transfer and Attention, with the same
Indexer, IndexShare and MTP query packing. The candidate sets
`sparse_kv_offload_config.reuse_resident_kv=false`. Each Plan still merges
the visible TopK rows of a request and produces one descriptor per unique
token. Each layer loads that entire selection, including tokens selected on
previous steps. The Plan skips resident classification and leaves cache
ownership and LRU metadata untouched. Reload-all shares one ABI-compatible
state buffer across layers and checks the installed kernel twice at startup
with the same selection. The resident buffer capacity and direct
request-level count path are shared by both arms. Build the updated A5
custom operator package before running either arm.

```bash
npu-run submit 2 --minutes 25 -- /usr/bin/bash \
  "$PWD/tools/a5_tp_shared_kv/moe_overlap/compare_moe_overlap.sh" --lru
```

Use `REPEATS=1 OUTPUT_TOKENS=96` for a smoke test. The checker compares
token IDs, verifies Prefill handoff and target and draft ACLGraph replay,
and checks that cross-layer KV prefetch stayed disabled for both arms.
