# SparseKvJointPlan on Atlas A5

The Ascend950 sparse KV offload decode path uses the ordered planner from [`hjh_sparse_offload` at `6996a6d9`](https://gitcode.com/lingyuehjh/ops-transformer/commit/6996a6d90c0a3c97a45d78da91f20ae14ee48bc0). The vLLM CANN name is `SparseKvJointPlan`. The row-wise `SparseKvPlan` serves the existing fallback for other configurations.

With `use_fused_overlap=false`, TopK 2048 and `max_model_len` up to 1,048,576, vLLM selects the joint planner for widths 1–8. Set `topk_buffer_size` to 4096 for widths 1–2, 8192 for widths 3–4, or 16384 for widths 5–8. Tiling uses the reported AIV count to select one, two, or four AIVs per request. Cooperative launches use a separate tiling key and scheduling mode.

The adapter sorts and deduplicates each Indexer row, groups query rows by request, and restores slots to the original Indexer order for SFA. Transfer copies each missing token once per request into that request's resident cache. Backbone layers that reuse the Indexer result also reuse the descriptors with their own KV payloads.

Rebuild the extension and vendor package in the configured A5 vLLM environment from the repository root. Then run the device smoke test at MTP3 and MTP7. Both cases cover cold fill, Transfer across two layers, and hot cache reuse with ragged query rows.

```bash
SOC_VERSION=ascend950dt_9582 COMPILE_CUSTOM_KERNELS=1 python -m pip install -v -e . --no-build-isolation --no-deps
JOINT_PLAN_NPU_TEST=1 python tests/ut/ops/test_sparse_kv_joint_plan.py -v
```
