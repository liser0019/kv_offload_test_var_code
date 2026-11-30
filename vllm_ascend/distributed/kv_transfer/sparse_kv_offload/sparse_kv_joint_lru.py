# SPDX-License-Identifier: Apache-2.0
"""Bridge vLLM's ragged decode rows to the fixed-width ordered KV planner."""

import torch


def supports_joint_plan(width, topk, capacity, max_token):
    if topk != 2048 or not 0 < max_token <= (1 << 20) or not 1 <= width <= 8:
        return False
    # Match the capacity contract in sparse_kv_joint_plan_config::MakeJointTiling.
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
):
    """Return ordered rows, stable/visible lengths and maps back to the Indexer order."""
    n = indices.shape[0]
    if n == 0 or query_ends is None or query_ends.shape != request_ids.shape:
        raise ValueError("Joint Plan requires query rows and one cumulative end per request")
    ends = query_ends.to(device=indices.device, dtype=torch.long)
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    lengths = ends - starts
    torch._assert_async(
        ((request_ids == 0) | ((lengths >= 0) & (lengths <= width) & (ends <= n))).all(),
        "Scheduled query rows exceed the joint Plan group width",
    )
    lane = torch.arange(width, device=indices.device)
    source = starts[:, None] + lane
    live = (source < ends[:, None]) & (request_ids[:, None] != 0)
    source = source.clamp(0, n - 1).flatten()
    torch._assert_async(((token_to_req >= 0) & (token_to_req < request_ids.numel())).all(), "Invalid request index")
    real_req = token_to_req.long().clamp(0, request_ids.numel() - 1)
    packed_row = real_req * width + torch.arange(n, device=indices.device) - starts[real_req]
    # Graph padding can map trailing inactive query rows back to request zero.
    valid_row = (torch.arange(n, device=indices.device) < ends[real_req]) & (request_ids[real_req] != 0)
    torch._assert_async(
        (
            ~live.flatten()
            | (real_req[source] == torch.arange(request_ids.numel(), device=indices.device).repeat_interleave(width))
        ).all(),
        "Query rows disagree with request boundaries",
    )
    packed_row = packed_row.clamp(0, source.numel() - 1)
    # Build the page lookup with two-dimensional indexing; expanding the full
    # request page table once per query can be much larger than TopK itself.
    page = indices.long() // block_size
    physical = block_table[real_req[:, None], page.clamp(0, block_table.shape[1] - 1)]
    valid = (
        (indices >= 0)
        & (indices < max_token)
        & (indices < visible[:, None])
        & (page < block_table.shape[1])
        & (physical >= 0)
        & (physical < host_blocks)
    )
    ordered, permutation = torch.where(valid, indices, max_token).sort(dim=1)
    # Multiple original entries can select the same token. Plan requires each
    # row to be strictly increasing. Equal entries write the same logical ID.
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    rank = first.cumsum(1, dtype=torch.long) - 1
    unique = torch.full_like(ordered, max_token).scatter_(1, rank, ordered)
    ordered = unique.index_select(0, source)
    ordered = torch.where(live.flatten()[:, None] & (ordered < max_token), ordered, -1).int()
    # Padding must not shorten the minimum stable prefix of the real query rows.
    stable = torch.where(live.flatten(), stable[source], max_token).int()
    visible = torch.where(live.flatten(), visible[source], 0).int()
    return ordered, stable, visible, permutation, rank, packed_row, valid_row


class SparseKVJointLru:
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
        for k_base, v_base in zip(host_k_bases, host_v_bases):
            self.host_bases.append(torch.tensor([k_base, v_base], dtype=torch.int64, device=device))
            self.state.append(
                (
                    torch.full((rows,), -1, dtype=torch.long, device=device),
                    torch.full((rows, capacity), -1, dtype=torch.int32, device=device),
                    torch.arange(capacity, dtype=torch.int32, device=device).repeat(rows, 1),
                    torch.zeros(rows, dtype=torch.int32, device=device),
                )
            )
        # All layers share descriptor buffers. A layer reusing the Indexer consumes
        # the immediately preceding owner's Plan on the same decode stream.
        self.miss_counts = torch.empty_like(self.requests)
        self.miss_tokens = torch.empty((rows, topk), dtype=torch.int32, device=device)
        self.miss_slots = torch.empty_like(self.miss_tokens)
        self.descriptors = None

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
        )
        last, cache, lru, modes = (t[:rows] for t in self.state[layer_id])
        slots = torch.empty_like(ordered)
        tokens, destinations = self.miss_tokens[:rows], self.miss_slots[:rows]
        counts = torch.empty_like(modes)
        workspace = ordered.new_empty((rows * 1024,))
        workspace[:rows].fill_(torch.iinfo(torch.int32).max)
        owners = torch.empty_like(modes)
        pages = ordered.new_empty((rows, self.capacity // self.block_size))
        torch.ops._C_ascend.npu_sparse_kv_joint_plan(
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
        torch._assert_async((workspace[:rows] >= 0).all(), "Sparse KV joint Plan rejected a request group")
        self.current_slots[: perm.shape[0]].scatter_(
            1, perm, torch.where(valid[:, None], slots[packed].gather(1, rank), -1)
        )
        # One packed descriptor prefix per request. Store the leader's KV at
        # physical row request_index; SFA uses the same compact page numbering.
        counts_by_request = self.miss_counts[:reqs]
        torch.sum(counts.view(reqs, self.width), dim=1, dtype=torch.int32, out=counts_by_request)
        self.descriptors = (
            counts_by_request,
            tokens.view(reqs, -1),
            destinations.view(reqs, -1),
            self.requests[:reqs],
            ordered.new_full((1,), reqs),
        )
        self.transfer_reused_plan(
            layer_id=layer_id,
            block_table=block_table,
            resident_k=resident_k,
            resident_v=resident_v,
            token_to_req=token_to_req,
        )

    def transfer_reused_plan(self, *, layer_id, block_table, resident_k, resident_v, token_to_req):
        if self.descriptors is None:
            raise RuntimeError("Sparse KV Transfer requires a preceding joint Plan")
        counts, tokens, slots, requests, active = self.descriptors
        torch.ops._C_ascend.npu_sparse_kv_transfer(
            counts,
            tokens,
            slots,
            requests,
            block_table,
            self.host_bases[layer_id],
            active,
            resident_k,
            resident_v,
            *self.transfer_attrs,
        )
