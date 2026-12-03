# SPDX-License-Identifier: Apache-2.0
"""Synthetic Prefill KV for measuring GLM sparse decode on A5."""

from itertools import groupby

import torch

from vllm.config import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorMetadata,
)
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    OFFLOAD_K_CACHE_CPU_INDEX,
    OFFLOAD_V_CACHE_CPU_INDEX,
    get_sparse_kv_offload_manager,
)

_LOGICAL_BLOCKS_PER_FILL = 64


class AscendDecodeBenchConnector(DecodeBenchConnector):
    """Run the normal KV allocator and decode path with an invented prefix."""

    def __init__(self, vllm_config, role: KVConnectorRole, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        transfer = vllm_config.kv_transfer_config
        init_ascend_config(vllm_config)
        offload = get_ascend_config().sparse_kv_offload_config
        if transfer.kv_role != "kv_consumer":
            raise ValueError("Synthetic GLM KV requires a Decode-only engine")
        if (
            not vllm_config.model_config.enforce_eager
            and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        ):
            raise ValueError("Synthetic GLM KV requires eager or FULL_DECODE_ONLY execution")
        if vllm_config.model_config.hf_text_config.model_type != "glm_moe_dsa":
            raise ValueError("Synthetic Ascend KV requires GLM-MoE-DSA")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Synthetic KV requires --no-enable-prefix-caching")
        if offload.enabled and (offload.keep_device_kv_cache or offload.use_fused_overlap):
            raise ValueError("Synthetic sparse decode requires the standard Host KV pool")
        self._group_targets: list[list[tuple[str, torch.Tensor]]] = []
        self._loaded: set[str] = set()
        self._offload = offload.enabled
        self._block_size = vllm_config.cache_config.block_size
        self._seed = int(transfer.get_from_extra_config("synthetic_seed", 2026))

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int) -> tuple[int, bool]:
        # Use the same asynchronous handoff as a real P/D receiver. The
        # scheduler recomputes one final token when the remote prefix is ready.
        tokens = max(0, request.num_tokens - num_computed_tokens)
        return tokens, tokens > 0

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._offload:
            manager = get_sparse_kv_offload_manager()
            owns_host = manager.tp_rank == 0 or manager.rank_local_host_pool
            host_layers = set(manager.offload_layer_names)
        else:
            owns_host = False
            host_layers = set()
        for group in self._kv_cache_config.kv_cache_groups:
            targets = []
            if group.kv_cache_spec.block_size != self._block_size:
                raise ValueError("Synthetic GLM KV requires equal logical block sizes")
            for name in group.layer_names:
                cache = kv_caches[name]
                tensors = cache if isinstance(cache, (tuple, list)) else (cache,)
                indexer = "indexer" in name.lower()
                if name in host_layers:
                    if not owns_host:
                        continue
                    tensors = (tensors[OFFLOAD_K_CACHE_CPU_INDEX], tensors[OFFLOAD_V_CACHE_CPU_INDEX])
                elif not indexer and len(tensors) != 2:
                    raise ValueError(f"Synthetic GLM benchmark requires split K/V storage for {name}")
                for index, tensor in enumerate(tensors):
                    kind = ("indexer" if index == 0 else "scale") if indexer else ("k" if index == 0 else "v")
                    if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
                        raise ValueError(f"Invalid synthetic KV tensor for {name}")
                    if not indexer and tensor.dtype != torch.bfloat16:
                        raise ValueError(f"Synthetic GLM benchmark requires BF16 main KV for {name}")
                    if tensor.shape[0] % self._kv_cache_config.num_blocks:
                        raise ValueError(f"Unexpected physical block count for {name}")
                    targets.append((kind, tensor))
            self._group_targets.append(targets)
        logger.info(
            "Ascend synthetic KV registered %s target tensors per cache group",
            [len(targets) for targets in self._group_targets],
        )

    def start_load_kv(self, forward_context, **kwargs) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, DecodeBenchConnectorMetadata):
            raise TypeError("Expected DecodeBenchConnectorMetadata")
        if not metadata.reqs_to_fill:
            return
        expected_groups = len(self._group_targets)
        for groups, token_count in metadata.reqs_to_fill.values():
            if len(groups) != expected_groups:
                raise ValueError("Synthetic KV group count differs from the registered cache")
            logical_blocks = (token_count + self._block_size - 1) // self._block_size
            for targets, blocks in zip(self._group_targets, groups):
                if len(blocks) != logical_blocks:
                    raise ValueError("Synthetic KV received an incomplete block table")
                self._fill_group(targets, blocks)
        # The scheduler collects completion from all workers before allowing
        # decode. TP0's CPU stores and each rank's HBM copies are complete here.
        torch.npu.synchronize()
        self._loaded.update(metadata.reqs_to_fill)
        logger.info(
            "Ascend synthetic KV ready requests=%d tokens=%d",
            len(metadata.reqs_to_fill),
            sum(tokens for _, tokens in metadata.reqs_to_fill.values()),
        )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[None, set[str]]:
        ready, self._loaded = self._loaded, set()
        return None, ready

    def _fill_group(self, targets: list[tuple[str, torch.Tensor]], blocks: list[int]) -> None:
        num_blocks = self._kv_cache_config.num_blocks
        if not all(0 < block < num_blocks for block in blocks):
            raise ValueError("Synthetic KV received a reserved or out-of-range block")
        for start in range(0, len(blocks), _LOGICAL_BLOCKS_PER_FILL):
            chunk = blocks[start:start + _LOGICAL_BLOCKS_PER_FILL]
            runs = []
            for _, span in groupby(enumerate(chunk), lambda item: item[1] - item[0]):
                items = list(span)
                runs.append((items[0][0], items[0][1], len(items)))
            patterns = {}
            for kind, tensor in targets:
                scale = tensor.shape[0] // num_blocks
                shape = (len(chunk) * scale, *tensor.shape[1:])
                key = kind, tensor.dtype, shape, tensor.device
                if key not in patterns:
                    patterns[key] = self._make_pattern(kind, tensor.dtype, shape, start).to(tensor.device)
                pattern = patterns[key]
                # Byte views work for FP8 cache copies even on backends that
                # do not expose general FP8 tensor arithmetic.
                output = tensor.view(torch.uint8)
                source = pattern.view(torch.uint8)
                for logical, physical, count in runs:
                    output[physical * scale:(physical + count) * scale].copy_(
                        source[logical * scale:(logical + count) * scale]
                    )

    def _make_pattern(self, kind: str, dtype: torch.dtype, shape: tuple[int, ...], start: int) -> torch.Tensor:
        # Logical block order and seed are independent of rank, physical
        # block IDs, and the placement of full MLA KV.
        salt = {"k": 1, "v": 2, "indexer": 3, "scale": 4}[kind]
        generator = torch.Generator(device="cpu").manual_seed(self._seed + 100003 * start + salt)
        if dtype == torch.int8:
            return torch.randint(-32, 32, shape, generator=generator, dtype=dtype)
        pattern = torch.rand(shape, generator=generator, dtype=torch.float32)
        if kind == "scale":
            return (0.005 + 0.02 * pattern).to(dtype)
        return ((pattern - 0.5) * 0.25).to(dtype)
