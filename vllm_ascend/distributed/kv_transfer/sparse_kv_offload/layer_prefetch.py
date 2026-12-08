# SPDX-License-Identifier: Apache-2.0
"""Schedule a shared Indexer group's next-layer KV transfer on a side stream."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


class KVTransferMode(IntEnum):
    HISTORY = 1
    TAIL = 2
    SORTED_TAIL = 3


@dataclass(slots=True)
class PrefetchCaptureStats:
    history_copies: int = 0
    serial_copies: int = 0
    serial_partitioned_copies: int = 0


_LAYER_NUMBER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _layer_number(name: str) -> int | None:
    match = _LAYER_NUMBER.search(name) if isinstance(name, str) else None
    return int(match.group(1)) if match is not None else None


def shared_layer_successors(
    layer_names: Sequence[str], indexer_types: Sequence[str], mtp_layer_id: int
) -> dict[int, tuple[int, int]]:
    """Map cache layer ID to (model layer number, next shared cache layer ID)."""
    cache_layers = {}
    for cache_id, name in enumerate(layer_names):
        if cache_id == mtp_layer_id:
            continue
        number = _layer_number(name)
        if number is None or number in cache_layers:
            raise ValueError(f"Cannot identify the IndexShare cache for layer {name}")
        cache_layers[number] = cache_id
    if set(cache_layers) != set(range(len(indexer_types))):
        raise ValueError("Cross-layer KV prefetch requires the complete target-layer IndexShare mapping")

    successors = {}
    for number, kind in enumerate(indexer_types):
        if kind.lower() == "full":
            continue
        if kind.lower() != "shared" or number == 0:
            raise ValueError(f"Unexpected IndexShare type {kind!r} for layer {number}")
        successors[cache_layers[number - 1]] = (number - 1, cache_layers[number])
    if not successors:
        raise ValueError("Cross-layer KV prefetch requires at least one shared Indexer layer")
    return successors


class SparseKVLayerPrefetch:
    def __init__(
        self,
        successors: dict[int, tuple[int, int]],
        transfer: Callable[[int, Tensor, KVTransferMode, int], None],
        npu,
        device,
        aiv_blocks: int,
        *,
        serial: bool = False,
    ):
        self.successors = successors
        self.transfer = transfer
        self.npu = npu
        self.device = device
        self.aiv_blocks = aiv_blocks
        self.stream = None if serial else npu.Stream(device=device)
        self.done_events = {} if serial else {target: npu.Event() for _, target in successors.values()}
        self.pending: tuple[int, int, Tensor] | None = None
        self.matched_down = False
        self.capture_stats: PrefetchCaptureStats | None = None

    @contextmanager
    def collect_capture_stats(self):
        stats = PrefetchCaptureStats()
        previous, self.capture_stats = self.capture_stats, stats
        try:
            yield stats
        finally:
            self.capture_stats = previous

    def stage(self, layer_id: int, block_table: Tensor) -> None:
        edge = self.successors.get(layer_id)
        if edge is not None:
            self.pending = (*edge, block_table)

    def before_down(self, layer_name: str, before_gmm2_event) -> None:
        if self.pending is None or self.matched_down:
            return
        previous, target, block_table = self.pending
        if _layer_number(layer_name) != previous:
            return

        # Observe the same MoE edges in both modes. The serial control defers
        # the HISTORY copy until the target Attention consumes the edge.
        if self.stream is not None:
            with self.npu.stream(self.stream):
                self.stream.wait_event(before_gmm2_event)
                self.transfer(target, block_table, KVTransferMode.HISTORY, self.aiv_blocks)
                self.done_events[target].record(self.stream)
            if self.capture_stats is not None:
                self.capture_stats.history_copies += 1
        self.matched_down = True

    def consume(self, layer_id: int, reuse_plan: bool) -> bool:
        """Join a scheduled copy before reading its slots or replacing its Plan."""
        pending, self.pending = self.pending, None
        matched_down, self.matched_down = self.matched_down, False
        if pending is None:
            return False
        _, target, block_table = pending
        if not matched_down:
            if self.capture_stats is not None and target == layer_id and reuse_plan:
                self.capture_stats.serial_copies += 1
            return False
        # Join any scheduled copy before rejecting a mismatched consumer.
        if self.stream is not None:
            self.npu.current_stream(self.device).wait_event(self.done_events[target])
        if target != layer_id or not reuse_plan:
            raise RuntimeError("Cross-layer KV prefetch reached a different IndexShare consumer")
        if self.stream is None:
            self.transfer(target, block_table, KVTransferMode.HISTORY, self.aiv_blocks)
            if self.capture_stats is not None:
                self.capture_stats.serial_partitioned_copies += 1
        return True
