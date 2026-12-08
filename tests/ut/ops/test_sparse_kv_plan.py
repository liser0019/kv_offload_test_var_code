# SPDX-License-Identifier: Apache-2.0
"""Host adapter regression and an optional smoke test against the installed A5 ops."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "sparse_kv_plan", ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_plan.py"
)
plan_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plan_module)


class SparseKvPlanTest(unittest.TestCase):
    def test_route(self):
        geometry = [(1, 4096), (2, 4096), (3, 8192), (4, 8192)] + [(width, 16384) for width in range(5, 9)]
        for width, cap in geometry:
            self.assertTrue(plan_module.supports_sparse_kv_plan(width, 2048, cap, 1048576))
            self.assertFalse(plan_module.supports_sparse_kv_plan(width, 2048, cap, 1048577))
            self.assertFalse(plan_module.supports_sparse_kv_plan(width, 1024, cap, 1048576))
        for width, cap in [(0, 4096), (3, 4096), (4, 16384), (8, 8192), (9, 16384)]:
            self.assertFalse(plan_module.supports_sparse_kv_plan(width, 2048, cap, 1048576))

    def test_ragged_rows_and_padding(self):
        indices = torch.tensor([[5, 1, 1, -1], [4, 3, 8, -1], [4, 1, 2, 0], [7, 7, 7, 7]], dtype=torch.int32)
        ordered, stable, visible, perm, rank, packed, valid = plan_module.prepare_joint_rows(
            indices,
            torch.tensor([11, 12]),
            torch.tensor([0, 0, 1, 0]),
            torch.tensor([2, 3]),
            torch.tensor([5, 5, 4, 8]),
            torch.tensor([6, 5, 4, 8]),
            torch.tensor([[0, 1], [-1, 0]]),
            4,
            2,
            32,
            2,
        )
        self.assertEqual(
            ordered.tolist(), [[1, -1, -1, -1], [3, -1, -1, -1]] + [[-1] * 4] * 2 + [[2, -1, -1, -1]] + [[-1] * 4] * 3
        )
        self.assertEqual(stable.tolist(), [5, 5, 32, 32, 4, 32, 32, 32])
        self.assertEqual(visible.tolist(), [6, 5, 0, 0, 4, 0, 0, 0])
        restored = torch.empty_like(indices).scatter_(
            1, perm, torch.where(valid[:, None], ordered[packed].gather(1, rank), -1)
        )
        self.assertEqual(restored.tolist(), [[-1, 1, 1, -1], [-1, 3, -1, -1], [-1, -1, 2, -1], [-1] * 4])

    def test_rejects_oversize_group(self):
        with self.assertRaisesRegex(RuntimeError, "group width"):
            plan_module.prepare_joint_rows(
                torch.zeros((3, 4), dtype=torch.int32),
                torch.tensor([11]),
                torch.zeros(3),
                torch.tensor([3]),
                torch.ones(3),
                torch.ones(3),
                torch.ones((1, 2)),
                2,
                2,
                32,
                2,
            )

    def test_ordered_input_matches_generic_with_page_holes_and_padding(self):
        indices = torch.tensor([[0, 1, 2, 3], [0, 2, 4, -1], [1, 3, 5, -1], [0, 1, 2, 3]], dtype=torch.int32)
        args = (
            indices, torch.tensor([11, 12]), torch.tensor([0, 0, 1, 0]),
            torch.tensor([2, 3]), torch.tensor([4, 4, 6, 6]), torch.tensor([4, 5, 6, 6]),
            torch.tensor([[-1, 0, 1], [0, -1, 1]]), 4, 2, 32, 2,
        )
        baseline = plan_module.prepare_joint_rows(*args)
        fast = plan_module.prepare_joint_rows(*args, ordered_topk=True)
        for i in (0, 1, 2, 5, 6):
            torch.testing.assert_close(fast[i], baseline[i])
        self.assertIsNone(fast[3])
        packed, valid = baseline[5:7]
        restored = torch.empty_like(indices).scatter_(
            1, baseline[3], torch.where(valid[:, None], baseline[0][packed].gather(1, baseline[4]), -1)
        )
        fast_restored = torch.where(valid[:, None], fast[0][packed].gather(1, fast[4]), -1)
        torch.testing.assert_close(fast_restored, restored)

    def test_capture_masks_mismatched_query_mapping_without_host_assert(self):
        for compiling, capturing in ((False, True), (True, False)):
            with (
                self.subTest(compiling=compiling, capturing=capturing),
                patch.object(torch.compiler, "is_compiling", return_value=compiling),
                patch.object(torch, "_assert_async", side_effect=AssertionError("Host assertion during capture")),
            ):
                ordered, _, visible, _, _, _, valid = plan_module.prepare_joint_rows(
                    torch.tensor([[0, 1], [0, 1]], dtype=torch.int32),
                    torch.tensor([11, 12]),
                    torch.tensor([0, 0]),
                    torch.tensor([1, 2]),
                    torch.tensor([2, 2]),
                    torch.tensor([2, 2]),
                    torch.tensor([[0], [1]]),
                    1,
                    2,
                    32,
                    2,
                    capturing=capturing,
                )
                self.assertEqual(ordered.tolist(), [[0, 1], [-1, -1]])
                self.assertEqual(visible.tolist(), [2, 0])
                self.assertEqual(valid.tolist(), [True, False])

    def test_adapter_with_reference_ops(self):
        # Model the fixed-width descriptor ABI and row-addressed Transfer on CPU.
        # The references cover cold fill and complete reuse for this fixture only.
        def plan(
            ids,
            ordered,
            stable,
            visible,
            mapping,
            active,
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
            capacity,
            limit,
            block,
        ):
            width = ordered.size(0) // len(ids)
            workspace[:ordered.size(0)].fill_(torch.iinfo(torch.int32).max)
            for request, identity in enumerate(ids):
                start = request * width
                group = slice(start, start + width)
                rows = ordered[group]
                unique = rows[rows >= 0].unique(sorted=True)
                slots[group] = torch.where(rows >= 0, torch.searchsorted(unique, rows), -1).int()
                remaining = 0
                reload_all = modes[start] == plan_module._RELOAD_ALL_ROW_MODE
                if reload_all or last[start] != identity:
                    if not reload_all:
                        last[start] = identity
                    remaining = len(unique)
                    tokens[group].view(-1)[:remaining] = unique
                    destinations[group].view(-1)[:remaining] = torch.arange(remaining)
                if counts.numel() == len(ids):
                    counts[request] = remaining
                else:
                    for lane in range(width):
                        counts[start + lane] = min(remaining, rows.shape[1])
                        remaining -= counts[start + lane].item()

        def transfer(
            counts,
            tokens,
            slots,
            mapping,
            pages,
            bases,
            active,
            k_buf,
            v_buf,
            topk,
            capacity,
            block,
            host_blocks,
            k_bytes,
            v_bytes,
        ):
            for row, count in enumerate(counts.tolist()):
                logical = tokens[row, :count].long()
                source = pages[mapping[row], logical // block] * block + logical % block
                for base, target in zip(bases.tolist(), (k_buf, v_buf)):
                    target[row, slots[row, :count].long(), 0] = self.host_sources[base][source]

        with (
            patch.object(torch.ops._C_ascend, "npu_sparse_kv_plan", plan, create=True),
            patch.object(torch.ops._C_ascend, "npu_sparse_kv_transfer", transfer, create=True),
        ):
            for width in (4, 8):
                with self.subTest(width=width):
                    self.exercise("cpu", width)
                    self.exercise("cpu", width, count_per_request=True)
                    self.exercise("cpu", width, reuse_resident_kv=False, count_per_request=True)

    def test_reload_all_startup_probe_detects_a_legacy_kernel(self):
        planner = plan_module.SparseKVPlanLru(
            width=4, max_requests=1, topk=2048, capacity=8192, max_token=4096, block_size=128,
            host_num_blocks=32, token_size_bytes_k=2, token_size_bytes_v=2,
            host_k_bases=[1], host_v_bases=[2], current_slots=torch.empty(4, 2048, dtype=torch.int32),
            device="cpu", reuse_resident_kv=False, enable_plan_request_miss_counts=True,
        )

        def publish(*args):
            args[10].fill_(1)  # Request-level count
            args[13][:4].fill_(torch.iinfo(torch.int32).max)

        def legacy(*args):
            publish(*args)
            args[14][0] = 1  # Legacy reset publishes a shared-leader mode.

        with patch.object(torch.ops._C_ascend, "npu_sparse_kv_plan", side_effect=publish, create=True) as compatible:
            planner.verify_reload_all_kernel("cpu")
            self.assertEqual(compatible.call_count, 2)
        with patch.object(torch.ops._C_ascend, "npu_sparse_kv_plan", side_effect=legacy, create=True):
            with self.assertRaisesRegex(RuntimeError, "does not support reload-all"):
                planner.verify_reload_all_kernel("cpu")

    def exercise(self, device, width, *, optimized=False, owner_transfer_aiv_blocks=64,
                 reuse_resident_kv=True, requests=2, count_per_request=False):
        k = 2048
        block = 128
        index = torch.arange(k, dtype=torch.int32, device=device)
        if not optimized:
            index = index.flip([0])
        if width <= 4:
            c = 4096 if width <= 2 else 8192
            context = 4096
            cold_misses = k if width == 1 else 3000
            first_group = [index, index + 952][:width] + [index] * max(0, width - 2)
        else:
            # Disjoint rows fill the entire 16K cache, so the descriptor list
            # spans all eight rows. The second request still has ragged input.
            c = context = cold_misses = 16384
            first_group = [index + row * k for row in range(width)]
        top = torch.stack(first_group + [index] * (requests - 1))
        rows = torch.tensor([0] * width + list(range(1, requests)), dtype=torch.int32, device=device)
        host_blocks = requests * context // block
        pages = torch.arange(host_blocks, dtype=torch.int32, device=device).reshape(requests, -1)
        # Integer payload is reinterpreted as BF16 to keep each source token bit-exact.
        host = (
            torch.arange(requests * context, dtype=torch.int32, device=device)
            .short()
            .view(torch.bfloat16)
            .reshape(-1, 1)
            .repeat(1, 32)
            .contiguous()
        )
        layer2 = (host.view(torch.int16) + 9).view(torch.bfloat16)
        self.host_sources = {tensor.data_ptr(): tensor for tensor in (host, layer2)}
        slots = torch.empty_like(top)
        planner = plan_module.SparseKVPlanLru(
            width=width,
            max_requests=requests,
            topk=k,
            capacity=c,
            max_token=context,
            block_size=block,
            host_num_blocks=host_blocks,
            token_size_bytes_k=64,
            token_size_bytes_v=64,
            host_k_bases=[host.data_ptr(), layer2.data_ptr()],
            host_v_bases=[host.data_ptr(), layer2.data_ptr()],
            current_slots=slots,
            device=device,
            enable_early_plan_transfer=optimized,
            enable_plan_request_miss_counts=count_per_request,
            owner_transfer_aiv_blocks=owner_transfer_aiv_blocks,
            reuse_resident_kv=reuse_resident_kv,
        )
        kw = dict(
            layer_id=0,
            req_ids=torch.arange(21, 21 + requests, device=device),
            topk_indices=top,
            stable_prefix_lens=torch.full_like(rows, context),
            visible_seq_lens=torch.full_like(rows, context),
            token_to_req=rows,
            query_ends=torch.arange(width, width + requests, device=device),
            block_table=pages,
            ordered_topk=optimized,
        )
        buffers = [torch.zeros((requests, c, 1, 32), dtype=torch.bfloat16, device=device) for _ in range(4)]

        def verify(buf, delta):
            observed = buf.view(torch.int16)[rows.long()[:, None], slots.long(), 0, 0].cpu().int()
            torch.testing.assert_close(observed, (top + rows[:, None] * context + delta).short().cpu().int())

        if not reuse_resident_kv:
            self.assertIs(planner.state[0], planner.state[1])
            if device != "cpu":
                planner.verify_reload_all_kernel(device)
        original_state = [tensor.clone() for tensor in planner.state[0]]
        expected_misses = [cold_misses] + [2048] * (requests - 1)
        planner.plan_and_transfer(**kw, resident_k=buffers[0], resident_v=buffers[1])
        self.assertEqual(planner.descriptors[0].tolist(), expected_misses)
        for count, tokens in zip(planner.descriptors[0].tolist(), planner.descriptors[1].cpu(), strict=True):
            self.assertTrue(bool((tokens[1:count] > tokens[:count-1]).all()))
        verify(buffers[0], 0)
        verify(buffers[1], 0)
        planner.transfer_reused_plan(
            layer_id=1, block_table=pages, resident_k=buffers[2], resident_v=buffers[3], token_to_req=rows
        )
        verify(buffers[2], 9)
        verify(buffers[3], 9)
        if not reuse_resident_kv:
            # The next call must reload every selected token even though the TopK
            # rows and request IDs match the previous call.
            host.view(torch.int16).add_(17)
        planner.plan_and_transfer(**kw, resident_k=buffers[0], resident_v=buffers[1])
        self.assertEqual(
            planner.descriptors[0].tolist(), [0] * requests if reuse_resident_kv else expected_misses
        )
        verify(buffers[0], 0 if reuse_resident_kv else 17)
        verify(buffers[1], 0 if reuse_resident_kv else 17)
        if not reuse_resident_kv:
            for current, original in zip(planner.state[0], original_state, strict=True):
                torch.testing.assert_close(current, original)

    @unittest.skipUnless(os.getenv("SPARSE_KV_PLAN_NPU_TEST") == "1", "requires built vLLM Ascend extension on A5")
    def test_device_chain(self):
        import torch_npu  # noqa: F401

        from vllm_ascend.utils import bootstrap_custom_op_env

        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        for width in (4, 8):
            with self.subTest(width=width):
                self.exercise("npu", width)
                self.exercise("npu", width, optimized=True)
                self.exercise("npu", width, optimized=True, count_per_request=True)
        self.exercise("npu", 4, optimized=True, owner_transfer_aiv_blocks=32)

    @unittest.skipUnless(os.getenv("SPARSE_KV_PLAN_NPU_TEST") == "1", "requires built vLLM Ascend extension on A5")
    def test_device_request_counts_clear_on_rejection(self):
        import torch_npu  # noqa: F401

        from vllm_ascend.utils import bootstrap_custom_op_env

        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        def ints(values):
            return torch.tensor(values, dtype=torch.int32, device="npu")

        width, requests, topk, capacity, limit, block = 4, 2, 2048, 8192, 4096, 128
        rows = requests * width
        ordered = torch.arange(topk, dtype=torch.int32, device="npu").repeat(rows, 1)
        mapping = ints([0] * width + [1] * width)
        stable = ints([limit] * rows)
        last = torch.full((rows,), -1, dtype=torch.long, device="npu")
        cache = ordered.new_full((rows, capacity), -1)
        lru = torch.arange(capacity, dtype=torch.int32, device="npu").repeat(rows, 1)
        counts = ordered.new_full((requests,), -1)
        status = ordered.new_empty((rows * topk // 2,))
        modes = ordered.new_zeros(rows)
        owners = ordered.new_empty(rows)
        pages = ordered.new_empty((rows, capacity // block))
        ids = torch.tensor([13, 27], dtype=torch.long, device="npu")

        def plan(active):
            counts.fill_(-999)
            torch.ops._C_ascend.npu_sparse_kv_plan(
                ids, ordered, stable, stable, mapping, ints([active]), last, cache, lru,
                torch.empty_like(ordered), counts, torch.empty_like(ordered), torch.empty_like(ordered),
                status, modes, owners, pages, capacity, limit, block,
            )
            return counts.tolist(), status[:rows].tolist()

        self.assertEqual(plan(rows)[0], [topk, topk])
        self.assertEqual(plan(rows)[0], [0, 0])
        mapping[-1] = 0
        ordered[:width].add_(topk)
        values, flags = plan(rows)
        self.assertEqual(values, [topk, 0])
        self.assertGreaterEqual(flags[0], 0)
        self.assertEqual(flags[width], -1)
        values, flags = plan(rows - 1)
        self.assertEqual(values, [0, 0])
        self.assertEqual(flags[0], -1)
        mapping[-1] = 1
        self.assertEqual(plan(width)[0], [0, 0])
        self.assertEqual(plan(rows)[0], [0, 0])

    @unittest.skipUnless(os.getenv("SPARSE_KV_PLAN_NPU_TEST") == "1", "requires built vLLM Ascend extension on A5")
    def test_device_reload_all(self):
        import torch_npu  # noqa: F401

        from vllm_ascend.utils import bootstrap_custom_op_env

        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        for width, requests in ((1, 2), (2, 2), (4, 2), (4, 20), (4, 40), (8, 2)):
            with self.subTest(width=width, requests=requests):
                self.exercise("npu", width, optimized=True, reuse_resident_kv=False, requests=requests, count_per_request=True)

    @unittest.skipUnless(os.getenv("SPARSE_KV_PLAN_NPU_TEST") == "1", "requires built vLLM Ascend extension on A5")
    def test_device_partitioned_transfer(self):
        import torch_npu  # noqa: F401

        from vllm_ascend.utils import bootstrap_custom_op_env

        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        def ints(values):
            return torch.tensor(values, dtype=torch.int32, device="npu")

        counts = ints([3, 3])
        tokens = ints([[4, 1, 2], [3, 0, 2]])
        slots = ints([[0, 1, 3], [2, 1, 0]])
        requests, active = ints([0, 1]), ints([2])
        pages, stable = ints([[2, 0, 1], [1, 2, 0]]), ints([[4, 2], [3, 3]])
        host_k = torch.arange(6, dtype=torch.int32, device="npu").short().view(torch.bfloat16)
        host_k = host_k[:, None].repeat(1, 16).contiguous()
        host_v = (host_k.view(torch.int16) + 16).view(torch.bfloat16)
        bases = torch.tensor([host_k.data_ptr(), host_v.data_ptr()], dtype=torch.int64, device="npu")
        resident_k = torch.zeros((2, 4, 16), dtype=torch.bfloat16, device="npu")
        resident_v = torch.zeros_like(resident_k)

        def copy(mode):
            torch.ops._C_ascend.npu_sparse_kv_transfer_subset(
                counts, tokens, slots, requests, pages, bases, active, stable, resident_k, resident_v,
                3, 4, 2, 3, 32, 32, mode, 4,
            )

        copy(1)
        self.assertEqual(resident_k.view(torch.int16)[:, :, 0].tolist(), [[0, 5, 0, 0], [4, 2, 0, 0]])
        # Recompute the MTP verification window before reading the tail.
        host_k.view(torch.int16).add_(32)
        host_v.view(torch.int16).add_(32)
        copy(2)
        self.assertEqual(resident_k.view(torch.int16)[:, :, 0].tolist(), [[34, 5, 0, 32], [4, 2, 37, 0]])
        self.assertEqual(resident_v.view(torch.int16)[:, :, 0].tolist(), [[50, 21, 0, 48], [20, 18, 53, 0]])
        expected_k, expected_v = resident_k.clone(), resident_v.clone()
        sorted_tokens, order = tokens.sort(dim=1)
        sorted_slots = slots.gather(1, order)
        tokens.copy_(sorted_tokens)
        slots.copy_(sorted_slots)
        resident_k.zero_()
        resident_v.zero_()
        copy(1)
        host_k.view(torch.int16).sub_(32)
        host_v.view(torch.int16).sub_(32)
        # Tail-only copy must preserve the existing history while reading the
        # same selected tail bytes as the general transfer.
        copy(3)
        self.assertEqual(resident_k.view(torch.int16)[:, :, 0].tolist(), [[2, 37, 0, 0], [36, 34, 5, 0]])
        self.assertEqual(resident_v.view(torch.int16)[:, :, 0].tolist(), [[18, 53, 0, 16], [52, 50, 21, 0]])
        resident_k.zero_()
        resident_v.zero_()
        copy(1)
        host_k.view(torch.int16).add_(32)
        host_v.view(torch.int16).add_(32)
        copy(3)
        torch.testing.assert_close(resident_k.view(torch.int16).cpu(), expected_k.view(torch.int16).cpu())
        torch.testing.assert_close(resident_v.view(torch.int16).cpu(), expected_v.view(torch.int16).cpu())


if __name__ == "__main__":
    unittest.main()
