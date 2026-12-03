# Long-context Decode sweep status — 2026-12-01

## Intended matrix

The runner was configured for the reduced five-target-layer + one-MTP GLM-5.2 model with graph replay:

| MTP | Context tokens | Batches | Modes |
| ---: | ---: | --- | --- |
| 3 | 102,400 | 8, 16, 24, 32 | Offload on/off |
| 3 | 262,144 | 4, 8, 16, 24 | Offload on/off |
| 3 | 350,000 | 1, 4, 8, 16 | Offload on/off |
| 0, 1, 7 | 262,144 | 4, 8, 16 | Offload on/off |

Each batch was configured for one warmup and two measured waves. The client uses a 32,768-token output per request, measures only the common Decode window after eight startup tokens, and excludes synthetic KV construction.

The launcher selects capture sizes automatically from MTP width.

| MTP tokens | Decode query width | Sparse capacity | Graph capture sizes for batch 1..32 |
| ---: | ---: | ---: | --- |
| 0 | 1 | 4096 | 1, 2, 4, 8, 16, 32 |
| 1 | 2 | 4096 | 2, 4, 8, 16, 32, 64 |
| 3 | 4 | 8192 | 4, 8, 16, 32, 64, 128 |
| 7 | 8 | 16384 | 8, 16, 32, 64, 128, 256 |

The generated command line was verified with a fake `vllm` executable for all four MTP values. This confirms argument construction, not NPU execution.

## Execution attempts

1. TP2 on NPU4/5 failed before graph capture because the default HCCL socket port 16666 was already bound by another process. The failure was `Communication_Error_Bind_IP_Port EI0020`.
2. TP2 on NPU6/7 with isolated HCCL port ranges failed during `HcclAllreduce`. The root error was `rtsMallocHost ... Resources are exhausted` while allocating 100 MiB pinned Host memory.
3. At that point the host load was above 100 and free RAM was 3.6 GiB on a 2.2 TiB host. A TP1 reduced-model attempt on NPU7 then stalled before model loading.
4. The host subsequently stopped completing the SSH banner, so further NPU runs were impossible without disturbing other users or restarting shared infrastructure.

No long-context TPS claim is made from these failed starts.

## 32K-output rerun after service recovery

The formal output length is now 32,768 tokens. The 32-token graph anchor below
is retained only as a smoke test.

The first usable-offload comparison used the reduced five-layer plus MTP model,
physical NPU 4-7, TP4, MTP3, `FULL_DECODE_ONLY`, 350,000 prompt tokens,
32,768 output tokens, batch 4, seed 2026, `MAX_MODEL_LEN=382768`, block size
128, and `gpu_memory_utilization=0.65`. The client measured the common Decode
window after each request had emitted eight startup tokens.

The Offload-off control completed all four requests with exactly 32,768 output
tokens and no preemption:

| Prompt | Output | Batch | Common window | Measured tokens | Decode TPS | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 350,000 | 32,768 | 4 | 618.760 s | 130,888 | **211.533 token/s** | 0 |

The four request wall times were 626.364-628.093 seconds. The server reported
`GPU KV cache size: 5,927,081 tokens`, or 15.48 requests at 382,768 tokens per
request. This proves that the reduced model has enough HBM for batch 4 with
offload disabled; the result does not show a capacity benefit from offload.

The matching Offload-on service captured `FULL_DECODE_ONLY`, initialized a
9.89 GiB TP-shared Host pool, and began decoding. It then stalled at 80,439
draft tokens and 114 accepted tokens. At approximately the same time, other
container jobs on NPU 4-7 grew to about 54 GiB per card and brought NPU 5/6 to
100% utilization. The vLLM runtime subsequently logged a three-minute stream
timeout and repeated shared-memory broadcast starvation messages. The run was
terminated as contaminated by concurrent workloads and has no TPS result.

The first Offload-on start also failed before model execution because the Host
pool port overlapped the TP-sized KV connector port range. Moving the Host pool
base outside that range resolved startup validation. This is a benchmark
command-line problem, not an operator failure.

Do not compute an on/off ratio from these two attempts. A valid On/Off pair
requires a low-noise window and the same process configuration on NPU 4-7.

### Batch-1 32K-output control

While the four unmanaged devices were repeatedly occupied by other containers,
a batch-1 control still completed with low-frequency external jobs present:

| Prompt | Output | Batch | GPU memory fraction | Common window | Measured tokens | Decode TPS | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 350,000 | 32,768 | 1 | 0.20 | 765.809 s | 32,756 | **42.773 token/s** | 0 |

The request wall time was 767.905 seconds. The stream reported 32,724 chunks;
the inter-chunk P50/P95 were 15.24/25.46 ms, and 35 chunks contained more than
one token because of MTP. The server exposed a KV-cache capacity of 1,348,070
tokens and captured and replayed `FULL_DECODE_ONLY`.

The matching Offload-on attempts did not reach a benchmark. Other containers
alternately released and reacquired HBM during vLLM startup, triggering its
memory-profile consistency guard, or grew to 70-84 GiB per card and drove all
four devices to 100% utilization. These attempts are startup or contention
failures, not Offload-on performance samples.

Raw Offload-off evidence is stored in
`tools/a5_tp_shared_kv/results/20261201-32k/off-batch1-42.773tps.json`.

## Established graph-mode anchor

The earlier graph-mode anchor used 3,072 synthetic tokens and a 32-token output, MTP3 and the reduced model. It is retained as a graph-path reference, not as the new 32K-output result:

| Batch | Offload off | Offload on |
| ---: | ---: | ---: |
| 1 | 61.272 token/s | 34.324 token/s |
| 4 | 227.814 token/s | 138.316 token/s |

Both modes captured and replayed `FULL_DECODE_ONLY`. The on result matched the earlier on eager output in 10/10 measured requests.

From this anchor, the offload-on path has about 38%–44% lower throughput when both modes can use the same batch. The on path scaled slightly better from batch 1 to 4, but not enough to overcome the constant per-layer Plan and Host-transfer cost.

## Reduced-model capacity estimate

The main sparse MLA KV components are 512 + 64 BF16 elements, or 1,152 bytes per token per target layer. With five target layers plus the MTP layer, the approximate main KV footprint is 6.75 KiB per token before alignment and runtime metadata.

| Context | Main KV per request | Main KV for batch 24 | Main KV for batch 32 |
| ---: | ---: | ---: | ---: |
| 100K | 0.66 GiB | 15.8 GiB | 21.1 GiB |
| 256K | 1.69 GiB | 40.5 GiB | 54.0 GiB |
| 350K | 2.31 GiB | 55.4 GiB | 73.8 GiB |

The reduced model weights occupy about 22 GiB. A 96 GiB card therefore can approach the batch limit near 350K context, especially after runtime buffers and Indexer KV. At 100K, batch 32 still leaves ample HBM for full KV, so Offload should not win there.

For Offload to improve throughput substantially, the Offload-off mode must hit a capacity-driven batch ceiling while the sparse on mode continues increasing batch. A useful comparison must therefore report `Bmax_off`, `Bmax_on`, TPS at the same batch, and peak TPS at each mode's own best batch.
