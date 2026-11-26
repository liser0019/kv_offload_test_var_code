# SparseKvJointPlan on Atlas A5

The Ascend950 sparse KV offload decode path uses the ordered joint planner from `lingyuehjh/ops-transformer`, branch `hjh_sparse_offload`, revision `ec1b2888bce0abd85203359e0098d6de0e26ff52`. Its local CANN name is `SparseKvJointPlan`. The existing `SparseKvPlan` has a different interface and remains available to its callers.

With `use_fused_overlap=false`, TopK 2048 and `max_model_len` up to 1,048,576, vLLM selects the joint planner for MTP0/1 with `topk_buffer_size=4096` or MTP3 with `topk_buffer_size=8192`. MTP3 uses two AIVs per request when the request groups fit in one launch wave. Other configurations use the existing path.

The adapter sorts and deduplicates each Indexer row, groups query rows by request, and restores slots to the original Indexer order for SFA. Transfer copies each missing token once per request into that request's resident cache. Backbone layers that reuse the Indexer result also reuse the descriptors with their own KV payloads.

Rebuild the extension and vendor package in the configured A5 vLLM environment from the repository root. Then run the device smoke test for cold fill, transfer across two layers and a second Plan call with hot cache.

```bash
SOC_VERSION=ascend950dt_9582 COMPILE_CUSTOM_KERNELS=1 python -m pip install -v -e . --no-build-isolation --no-deps
JOINT_PLAN_NPU_TEST=1 python tests/ut/ops/test_sparse_kv_joint_plan.py -v
```
