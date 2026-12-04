# Ordered QuantLightningIndexer on Atlas A5

This is the ordered FP8 Indexer from [ops-transformer at `6996a6d9`](https://gitcode.com/lingyuehjh/ops-transformer/tree/6996a6d90c0a3c97a45d78da91f20ae14ee48bc0/attention/quant_lightning_indexer_ordered). Its shared kernel headers come from the same revision. The imported sources retain the CANN Open Software License Agreement in [LICENSE](LICENSE).

The vLLM-Ascend A5 build packages the device operator and registers `torch.ops._C_ascend.npu_quant_lightning_indexer_ordered`. The adapter uses TND queries, PA_BSND keys, causal sparse mode and TopK 2048. It returns logical token indices in ascending order within each query row, with `-1` padding.

For a source install in a configured A5 environment, use the normal vLLM-Ascend build:

```bash
SOC_VERSION=ascend950dt_9582 COMPILE_CUSTOM_KERNELS=1 \
    python -m pip install -v -e . --no-build-isolation --no-deps
```

Set `"enable_sparse_li_c8": true` in the existing `--additional-config` JSON. On Atlas A5, eligible FP8 Indexer layers use the ordered operator by default. Set `"enable_ordered_quant_lightning_indexer": false` to run the native quantized Indexer for comparison. For a KV replay benchmark, use a dump captured with the same FP8 Indexer K and scale caches. SparseKvJointPlan continues to validate and pack the selected indices through its existing adapter.
