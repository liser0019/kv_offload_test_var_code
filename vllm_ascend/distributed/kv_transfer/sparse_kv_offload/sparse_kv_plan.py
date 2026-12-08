# SPDX-License-Identifier: Apache-2.0
"""Bridge vLLM's ragged decode rows to the fixed-width ordered KV planner."""

import torch

DEFAULT_FULL_TRANSFER_AIV_BLOCKS = 64
FULL_TRANSFER_MODE = 0
# RowMode::kReloadAll in the SparseKvPlan device kernel.
_RELOAD_ALL_ROW_MODE = -2


def supports_sparse_kv_plan(width, topk, capacity, max_token):
    if topk != 2048 or not 0 < max_token <= (1 << 20) or not 1 <= width <= 8:
        return False
    # Match the capacity contract in sparse_kv_plan_config::MakeJointTiling.
    required_capacity = 4096 if width <= 2 else (8192 if width <= 4 else 16384)
    return capacity == required_capacity


def prepare_joint_rows(
    indices,
    request_ids,
    token_to_req,
    query_ends,
    stable,
    visible,
    block_table,
    width,
    block_size,
    max_token,
    host_blocks,
    *,
    capturing=False,
    ordered_topk=False,
):
    """Return ordered rows, stable/visible lengths and maps back to the Indexer order."""
    n = indices.shape[0]
    if n == 0 or query_ends is None or query_ends.shape != request_ids.shape:
        raise ValueError("SparseKvPlan requires query rows and one cumulative end per request")
    ends = query_ends.to(device=indices.device, dtype=torch.long)
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    lengths = ends - starts
    well_formed = (starts >= 0) & (lengths >= 0) & (lengths <= width) & (ends <= n)
    req_in_range = (token_to_req >= 0) & (token_to_req < request_ids.numel())
    # The Ascend implementation of _assert_async reads the scalar on the
    # Host. Dynamo expands Python bool branches while tracing, so check the
    # compiler state as well as the runtime capture flag.
    runtime_checks = not torch.compiler.is_compiling() and not capturing
    if runtime_checks:
        torch._assert_async(
            ((request_ids == 0) | well_formed).all(), "Scheduled query rows exceed the SparseKvPlan group width"
        )
        torch._assert_async(req_in_range.all(), "Invalid request index")
    lane = torch.arange(width, device=indices.device)
    source = starts[:, None] + lane
    live = (source < ends[:, None]) & (request_ids[:, None] != 0) & well_formed[:, None]
    source = source.clamp(0, n - 1).flatten()
    real_req = token_to_req.long().clamp(0, request_ids.numel() - 1)
    row = torch.arange(n, device=indices.device)
    packed_row = real_req * width + row - starts[real_req]
    # Graph padding can map trailing inactive query rows back to request zero.
    valid_row = (
        req_in_range & well_formed[real_req] & (row >= starts[real_req]) & (row < ends[real_req])
        & (request_ids[real_req] != 0)
    )
    group = torch.arange(request_ids.numel(), device=indices.device).repeat_interleave(width)
    rows_agree = req_in_range[source] & (real_req[source] == group)
    if runtime_checks:
        torch._assert_async((~live.flatten() | rows_agree).all(), "Query rows disagree with request boundaries")
    live = live.flatten() & rows_agree
    packed_row = packed_row.clamp(0, source.numel() - 1)
    # Build the page lookup with two-dimensional indexing; expanding the full
    # request page table once per query can be much larger than TopK itself.
    page = indices.long() // block_size
    physical = block_table.index_select(0, real_req).gather(1, page.clamp(0, block_table.shape[1] - 1))
    valid = (
        (indices >= 0)
        & (indices < max_token)
        & (indices < visible[:, None])
        & (page < block_table.shape[1])
        & (physical >= 0)
        & (physical < host_blocks)
    )
    if ordered_topk:
        # The producer guarantees strictly increasing, unique valid positions.
        # Page filtering can leave holes. Compact them without sorting, using
        # a separate destination for masked positions.
        columns = indices.shape[1]
        rank = torch.where(valid, valid.cumsum(1, dtype=torch.long) - 1, columns)
        unique = indices.new_full((n, columns + 1), max_token).scatter_(
            1, rank, torch.where(valid, indices, max_token)
        )[:, :columns]
        # A row with masked positions has at least one unused output entry.
        rank = rank.clamp_max(columns - 1)
        permutation = None
    else:
        ordered, permutation = torch.where(valid, indices, max_token).sort(dim=1)
        # Equal entries write the same logical ID.
        first = torch.ones_like(ordered, dtype=torch.bool)
        first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
        rank = first.cumsum(1, dtype=torch.long) - 1
        unique = torch.full_like(ordered, max_token).scatter_(1, rank, ordered)
    ordered = unique.index_select(0, source)
    ordered = torch.where(live[:, None] & (ordered < max_token), ordered, -1).int()
    # Padding must not shorten the minimum stable prefix of the real query rows.
    stable = torch.where(live, stable[source], max_token).int()
    visible = torch.where(live, visible[source], 0).int()
    return ordered, stable, visible, permutation, rank, packed_row, valid_row


class SparseKVPlanLru:
    def __init__(
        self,
        *,
        width,
        max_requests,
        topk,
        capacity,
        max_token,
        block_size,
        host_num_blocks,
        token_size_bytes_k,
        token_size_bytes_v,
        host_k_bases,
        host_v_bases,
        current_slots,
        device,
        enable_layer_prefetch=False,
        enable_early_plan_transfer=False,
        enable_plan_request_miss_counts=False,
        owner_transfer_aiv_blocks=DEFAULT_FULL_TRANSFER_AIV_BLOCKS,
        draft_layer_id=-1,
        reuse_resident_kv=True,
    ):
        self.width, self.topk, self.capacity = width, topk, capacity
        self.max_token, self.block_size, self.host_blocks = max_token, block_size, host_num_blocks
        self.transfer_attrs = (
            width * topk,
            capacity,
            block_size,
            host_num_blocks,
            token_size_bytes_k,
            token_size_bytes_v,
        )
        self.current_slots = current_slots
        self.requests = torch.arange(max_requests, dtype=torch.int32, device=device)
        self.token_to_req = self.requests.repeat_interleave(width)
        rows = max_requests * width
        self.state = []
        self.host_bases = []
        # The ABI still requires the full cache and LRU shapes. Reload-all
        # leaves both buffers untouched, so every layer can share one pair.
        reload_state = None if reuse_resident_kv else self._make_reload_state(rows, device)
        for k_base, v_base in zip(host_k_bases, host_v_bases):
            self.host_bases.append(torch.tensor([k_base, v_base], dtype=torch.int64, device=device))
            self.state.append(
                reload_state if reload_state is not None else (
                    torch.full((rows,), -1, dtype=torch.long, device=device),
                    torch.full((rows, capacity), -1, dtype=torch.int32, device=device),
                    torch.arange(capacity, dtype=torch.int32, device=device).repeat(rows, 1),
                    torch.zeros((rows,), dtype=torch.int32, device=device),
                )
            )
        # All layers share descriptor buffers. A layer reusing the Indexer consumes
        # the immediately preceding owner's Plan on the same decode stream.
        self.miss_counts = torch.empty_like(self.requests)
        self.miss_tokens = torch.empty((rows, topk), dtype=torch.int32, device=device)
        self.miss_slots = torch.empty_like(self.miss_tokens)
        self.descriptors = None
        self.enable_layer_prefetch = enable_layer_prefetch
        # A single query already produces one count per request.
        self.count_per_request = enable_plan_request_miss_counts and width > 1
        self.owner_transfer_aiv_blocks = owner_transfer_aiv_blocks
        self.draft_layer_id = draft_layer_id
        self.transfer_stable_prefix_lens = None
        self.owner_transfer_stream = torch.npu.Stream(device=device) if enable_early_plan_transfer else None
        self.owner_transfer_events = {
            layer: (torch.npu.Event(), torch.npu.Event())
            for layer in range(len(self.state)) if layer != draft_layer_id
        } if enable_early_plan_transfer else {}

    def _make_reload_state(self, rows, device):
        return (
            torch.full((rows,), -1, dtype=torch.long, device=device),
            torch.empty((rows, self.capacity), dtype=torch.int32, device=device),
            torch.empty((rows, self.capacity), dtype=torch.int32, device=device),
            torch.full((rows,), _RELOAD_ALL_ROW_MODE, dtype=torch.int32, device=device),
        )

    def verify_reload_all_kernel(self, device):
        """Reject older installed kernels before allocating a Decode graph."""
        rows = self.width
        last, cache, lru, modes = self._make_reload_state(rows, device)
        topk = torch.full((rows, self.topk), -1, dtype=torch.int32, device=device)
        topk[:, 0] = 0
        limits = topk.new_ones(rows)
        slots, tokens, destinations = (torch.empty_like(topk) for _ in range(3))
        counts = topk.new_empty((1 if self.count_per_request else rows,))
        workspace = topk.new_empty((rows * self.topk // 2,))
        resident_rows = topk.new_empty(rows)
        pages = topk.new_empty((rows, self.capacity // self.block_size))
        request = last.new_full((1,), 1)
        mapping = topk.new_zeros(rows)
        active = topk.new_full((1,), rows)
        for _ in range(2):
            counts.fill_(-1)
            torch.ops._C_ascend.npu_sparse_kv_plan(
                request, topk, limits, limits, mapping, active, last, cache, lru, slots, counts,
                tokens, destinations, workspace, modes, resident_rows, pages, self.capacity,
                self.max_token, self.block_size,
            )
            expected = [1] if self.count_per_request else [1] + [0] * (rows - 1)
            if (
                counts.tolist() != expected
                or modes.tolist() != [_RELOAD_ALL_ROW_MODE] * rows
                or last.tolist() != [-1] * rows
                or int(workspace[0].item()) < 0
            ):
                raise RuntimeError("Installed SparseKvPlan does not support reload-all; rebuild the A5 operator package")

    def plan_and_transfer(
        self,
        *,
        layer_id,
        req_ids,
        topk_indices,
        stable_prefix_lens,
        visible_seq_lens,
        token_to_req,
        query_ends,
        block_table,
        resident_k,
        resident_v,
        capturing=False,
        ordered_topk=False,
    ):
        reqs = req_ids.numel()
        rows = reqs * self.width
        ordered, stable, visible, perm, rank, packed, valid = prepare_joint_rows(
            topk_indices,
            req_ids,
            token_to_req,
            query_ends,
            stable_prefix_lens,
            visible_seq_lens,
            block_table,
            self.width,
            self.block_size,
            self.max_token,
            self.host_blocks,
            capturing=capturing,
            ordered_topk=ordered_topk,
        )
        last, cache, lru, modes = (t[:rows] for t in self.state[layer_id])
        slots = torch.empty_like(ordered)
        tokens, destinations = self.miss_tokens[:rows], self.miss_slots[:rows]
        counts_by_request = self.miss_counts[:reqs]
        counts = counts_by_request if self.count_per_request else torch.empty_like(modes)
        # Put the Transfer launch's scalar input on the stream before Plan.
        active_requests = ordered.new_full((1,), reqs) if self.count_per_request else None
        workspace = ordered.new_empty((rows * 1024,))
        if not self.count_per_request:
            workspace[:rows].fill_(torch.iinfo(torch.int32).max)
        owners = torch.empty_like(modes)
        pages = ordered.new_empty((rows, self.capacity // self.block_size))
        torch.ops._C_ascend.npu_sparse_kv_plan(
            req_ids,
            ordered,
            stable,
            visible,
            self.token_to_req[:rows],
            ordered.new_full((1,), rows),
            last,
            cache,
            lru,
            slots,
            counts,
            tokens,
            destinations,
            workspace,
            modes,
            owners,
            pages,
            self.capacity,
            self.max_token,
            self.block_size,
        )
        events = self.owner_transfer_events.get(layer_id)
        if not self.count_per_request:
            valid = self._check_plan_result(workspace, reqs, token_to_req, valid, capturing, counts)
            if events is None:
                self._restore_slots(slots, packed, rank, perm, valid)
            torch.sum(counts.view(reqs, self.width), dim=1, dtype=torch.int32, out=counts_by_request)
            active_requests = ordered.new_full((1,), reqs)
        # One packed descriptor prefix per request. The grouped count output
        # is zero for rejected requests, so Transfer can consume it directly.
        self.descriptors = (
            counts_by_request,
            tokens.view(reqs, -1),
            destinations.view(reqs, -1),
            self.requests[:reqs],
            active_requests,
        )
        if self.enable_layer_prefetch:
            self.transfer_stable_prefix_lens = stable.view(reqs, self.width)
        transfer_args = dict(
            layer_id=layer_id,
            block_table=block_table,
            resident_k=resident_k,
            resident_v=resident_v,
            token_to_req=token_to_req,
        )
        if layer_id != self.draft_layer_id and self.owner_transfer_aiv_blocks != DEFAULT_FULL_TRANSFER_AIV_BLOCKS:
            transfer_args["aiv_blocks"] = self.owner_transfer_aiv_blocks
        if events is None:
            if self.count_per_request:
                valid = self._check_plan_result(workspace, reqs, token_to_req, valid, capturing)
                self._restore_slots(slots, packed, rank, perm, valid)
            self.transfer_reused_plan(**transfer_args)
        else:
            ready, done = events
            main_stream = torch.npu.current_stream(slots.device)
            ready.record(main_stream)
            with torch.npu.stream(self.owner_transfer_stream):
                self.owner_transfer_stream.wait_event(ready)
                self.transfer_reused_plan(**transfer_args)
                block_table.record_stream(self.owner_transfer_stream)
                self.descriptors[4].record_stream(self.owner_transfer_stream)
                done.record(self.owner_transfer_stream)
            if self.count_per_request:
                valid = self._check_plan_result(workspace, reqs, token_to_req, valid, capturing)
            self._restore_slots(slots, packed, rank, perm, valid)
            main_stream.wait_event(done)

    def _check_plan_result(self, workspace, reqs, token_to_req, valid, capturing, row_counts=None):
        status = workspace[:reqs * self.width]
        if torch.compiler.is_compiling() or capturing:
            rejected = (status.view(reqs, self.width) < 0).any(dim=1)
            if row_counts is not None:
                row_counts.view(reqs, self.width).masked_fill_(rejected[:, None], 0)
            return valid & ~rejected[token_to_req.long().clamp(0, reqs - 1)]
        torch._assert_async((status >= 0).all(), "SparseKvPlan rejected a request group")
        return valid

    def _restore_slots(self, slots, packed, rank, permutation, valid):
        restored = torch.where(valid[:, None], slots[packed].gather(1, rank), -1)
        if permutation is None:
            self.current_slots[:restored.shape[0]].copy_(restored)
        else:
            self.current_slots[:restored.shape[0]].scatter_(1, permutation, restored)

    def transfer_reused_plan(
        self, *, layer_id, block_table, resident_k, resident_v, token_to_req,
        aiv_blocks=DEFAULT_FULL_TRANSFER_AIV_BLOCKS,
    ):
        if self.descriptors is None:
            raise RuntimeError("Sparse KV Transfer requires a preceding SparseKvPlan call")
        counts, tokens, slots, requests, active = self.descriptors
        inputs = (
            counts,
            tokens,
            slots,
            requests,
            block_table,
            self.host_bases[layer_id],
            active,
        )
        if aiv_blocks == DEFAULT_FULL_TRANSFER_AIV_BLOCKS:
            torch.ops._C_ascend.npu_sparse_kv_transfer(*inputs, resident_k, resident_v, *self.transfer_attrs)
        else:
            # Full-copy tiling ignores the stable-prefix argument. The subset
            # binding lets us specify the grid and still run the full-copy mode.
            torch.ops._C_ascend.npu_sparse_kv_transfer_subset(
                *inputs, active, resident_k, resident_v, *self.transfer_attrs, FULL_TRANSFER_MODE, aiv_blocks
            )

    def transfer_reused_plan_subset(self, layer_id, block_table, resident_k, resident_v, mode, aiv_blocks, *, stream=None):
        stable = self.transfer_stable_prefix_lens
        if self.descriptors is None or stable is None:
            raise RuntimeError("Partitioned Sparse KV Transfer requires the IndexShare owner's Plan")
        counts, tokens, slots, requests, active = self.descriptors
        torch.ops._C_ascend.npu_sparse_kv_transfer_subset(
            counts,
            tokens,
            slots,
            requests,
            block_table,
            self.host_bases[layer_id],
            active,
            stable,
            resident_k,
            resident_v,
            *self.transfer_attrs,
            int(mode),
            aiv_blocks,
        )
        if stream is not None:
            for tensor in (block_table, active, stable):
                tensor.record_stream(stream)
