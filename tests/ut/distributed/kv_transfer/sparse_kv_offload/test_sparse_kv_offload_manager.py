import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import (
    sparse_kv_offload_manager as manager_module,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    SparseKVOffloadManager,
    allocate_kv_offload_topk_buffer_pair,
    get_kv_offload_topk_buffer_rows,
    get_sparse_kv_offload_cpu_pool_size_bytes,
    plan_sparse_kv_offload_memory,
    uses_sparse_kv_plan,
)
from vllm_ascend.utils import AscendDeviceType


class _FakeKVCacheSpec:
    def __init__(
        self,
        *,
        page_size_bytes,
        max_blocks_per_request,
        store_on_host,
        block_size=128,
    ):
        self.page_size_bytes = page_size_bytes
        self.max_blocks_per_request = max_blocks_per_request
        self.store_on_host = store_on_host
        self.block_size = block_size

    def max_memory_usage_bytes(self, _vllm_config):
        return self.max_blocks_per_request * self.page_size_bytes


def _make_memory_plan_inputs(max_num_seqs=2):
    specs = {
        "host.0": _FakeKVCacheSpec(
            page_size_bytes=1024,
            max_blocks_per_request=100,
            store_on_host=True,
        ),
        "host.1": _FakeKVCacheSpec(
            page_size_bytes=1024,
            max_blocks_per_request=100,
            store_on_host=True,
        ),
        "device.0": _FakeKVCacheSpec(
            page_size_bytes=512,
            max_blocks_per_request=100,
            store_on_host=False,
        ),
    }
    vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
    alignment_reserve = 2 * manager_module._CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    return specs, vllm_config, alignment_reserve


class TestA5SharedHostPool(unittest.TestCase):
    def make_manager(self, rank):
        manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
        manager.tp_rank = rank
        manager.tp_size = 2
        manager.tp_group = MagicMock()
        manager.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=3),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"memfabric_transfer_protocol": "device_urma"}
            ),
        )
        manager.sparse_kv_offload_config = SimpleNamespace(
            a5_host_pool_scope="tp_shared",
            a5_shared_pool_port_base=18500,
        )
        manager.use_fused_overlap = False
        manager.uses_simt_lru = True
        manager.rank_local_host_pool = False
        manager.a5_tp_shared_host_pool = True
        return manager

    def test_only_owner_allocates_backing(self):
        fabric = MagicMock()
        fabric.OffloadConfig.side_effect = SimpleNamespace
        fabric.initialize.return_value = 0
        with patch.object(manager_module, "offload", fabric):
            for rank, expected_size in enumerate((4096, 0)):
                self.make_manager(rank)._initialize_offload_pool(4096)
                config = fabric.initialize.call_args.args[0]
                self.assertEqual((config.rank_id, config.world_size), (rank, 2))
                self.assertEqual((config.reserve_size, config.alloc_size), (4096, expected_size))
                self.assertEqual(config.flags, fabric.OFFLOAD_FLAG_ACL_SHARED_HOST)
                self.assertEqual(config.scene, fabric.Scene.SHARED)
                self.assertEqual(config.store_url, "tcp://127.0.0.1:18503")

    def test_peer_translates_shared_host_addresses_on_its_own_device(self):
        manager = self.make_manager(1)
        manager._broadcast_shared_pool_metadata = MagicMock()
        manager.hvas_k_bases = [1000, 2000]
        manager.hvas_v_bases = [3000, 4000]
        fabric = SimpleNamespace(get_dva=MagicMock(side_effect=lambda addr: addr + 5000))
        with patch.object(manager_module, "offload", fabric):
            manager._initialize_pool_address_tables()
        manager._broadcast_shared_pool_metadata.assert_called_once()
        self.assertEqual(manager.dvas_k_bases, [6000, 7000])
        self.assertEqual(manager.dvas_v_bases, [8000, 9000])

    def test_shared_decode_orders_old_reads_write_and_new_reads(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                manager = self.make_manager(rank)
                trace = MagicMock()
                manager._shared_pool_read_events = {"layer": trace.read_event}
                manager._shared_pool_device_fence = None
                manager.tp_group = trace.tp
                manager._offload_new_kv_on_current_stream = trace.write
                manager._npu_runtime = trace.npu
                args = ("layer", None, None, None, None, None, None, None)
                manager.offload_new_kv(*args)
                expected = [call.read_event.synchronize(), call.tp.barrier()]
                if rank == 0:
                    expected += [
                        call.write(*args, False),
                        call.npu.current_stream(),
                        call.npu.current_stream().synchronize(),
                    ]
                self.assertEqual(trace.mock_calls, expected + [call.tp.barrier()])

    def test_shared_decode_capture_fences_the_single_writer(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                manager = self.make_manager(rank)
                trace = MagicMock()
                manager._shared_pool_device_fence = trace.fence
                manager.tp_group = trace.tp
                manager._offload_new_kv_on_current_stream = trace.write
                args = ("layer", None, None, None, None, None, None, None)
                with patch.object(manager_module.torch.distributed, "all_reduce", trace.reduce):
                    manager.offload_new_kv(*args, capturing=True)
                fence = call.reduce(trace.fence, group=trace.tp.device_group)
                write = [call.write(*args, False)] if rank == 0 else []
                self.assertEqual(trace.mock_calls, [fence, *write, fence])

    def test_shared_pool_requires_matching_memfabric(self):
        fabric = SimpleNamespace(get_dva=lambda addr: addr)
        with (
            patch.object(manager_module, "offload", fabric),
            self.assertRaisesRegex(RuntimeError, "OFFLOAD_FLAG_ACL_SHARED_HOST"),
        ):
            self.make_manager(0)._initialize_offload_pool(4096)

    def test_shared_refill_records_the_last_host_read(self):
        manager = self.make_manager(1)
        manager.uses_sparse_kv_plan = False
        manager._shared_pool_read_events = {}
        manager._shared_pool_device_fence = None
        trace = MagicMock()
        manager._npu_runtime = trace.npu
        manager._onload_topk_kv_impl = trace.refill
        args = ("layer", 1, 1, None, None, None, None, None, None)
        manager.onload_topk_kv(*args)
        self.assertEqual(
            trace.mock_calls,
            [
                call.refill(*args, None, False, False),
                call.npu.Event(),
                call.npu.current_stream(),
                call.npu.Event().record(trace.npu.current_stream.return_value),
            ],
        )
        self.assertIs(manager._shared_pool_read_events["layer"], trace.npu.Event.return_value)


class TestSparseKVOffloadMemoryPlanning(unittest.TestCase):
    def test_non_a3_is_rejected(self):
        with (
            patch.object(manager_module, "_SPARSE_KV_OFFLOAD_MANAGER", None),
            patch.object(manager_module, "get_ascend_device_type", return_value=AscendDeviceType.A2),
            self.assertRaisesRegex(RuntimeError, "Sparse KV offload supports Atlas A3 and A5"),
        ):
            manager_module.init_sparse_kv_offload_manager(None, None, None)

    def test_memory_plan_is_limited_by_active_workload(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        budget = plan_sparse_kv_offload_memory(
            kv_cache_spec=specs,
            vllm_config=vllm_config,
            available_device_memory_bytes=1000 * 512,
            dram_limit_bytes=alignment_reserve + 1000 * 2048,
            keep_device_kv_cache=False,
        )

        self.assertEqual(budget.npu_limit_blocks, 1000)
        self.assertEqual(budget.dram_limit_blocks, 1000)
        self.assertEqual(budget.workload_limit_blocks, 201)
        self.assertEqual(budget.final_num_blocks, 201)
        self.assertEqual(budget.final_planner_bytes, 201 * (2048 + 512))
        self.assertEqual(budget.planned_host_bytes, 201 * 2048)
        self.assertEqual(budget.planned_device_bytes, 201 * 512)
        self.assertEqual(budget.limiting_factor, "workload")

    def test_memory_plan_is_limited_by_dram_capacity(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        budget = plan_sparse_kv_offload_memory(
            kv_cache_spec=specs,
            vllm_config=vllm_config,
            available_device_memory_bytes=1000 * 512,
            dram_limit_bytes=alignment_reserve + 150 * 2048,
            keep_device_kv_cache=False,
        )

        self.assertEqual(budget.dram_limit_blocks, 150)
        self.assertEqual(budget.final_num_blocks, 150)
        self.assertEqual(budget.limiting_factor, "dram")

    def test_warning_when_dram_budget_caps_npu_utilization(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        with self.assertLogs(manager_module.logger, level="WARNING") as logs:
            plan_sparse_kv_offload_memory(
                kv_cache_spec=specs,
                vllm_config=vllm_config,
                available_device_memory_bytes=1000 * 512,
                dram_limit_bytes=alignment_reserve + 500 * 2048,
                keep_device_kv_cache=False,
            )
        self.assertTrue(any("dram_size_per_dp_GB" in line for line in logs.output))

    def test_no_warning_when_dram_budget_not_below_npu(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        with patch.object(manager_module.logger, "warning_once") as mock_warn:
            plan_sparse_kv_offload_memory(
                kv_cache_spec=specs,
                vllm_config=vllm_config,
                available_device_memory_bytes=1000 * 512,
                dram_limit_bytes=alignment_reserve + 1000 * 2048,
                keep_device_kv_cache=False,
            )
        mock_warn.assert_not_called()

    def test_keep_device_cache_counts_full_npu_page(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()
        total_page_size = 2048 + 512

        budget = plan_sparse_kv_offload_memory(
            kv_cache_spec=specs,
            vllm_config=vllm_config,
            available_device_memory_bytes=125 * total_page_size,
            dram_limit_bytes=alignment_reserve + 1000 * 2048,
            keep_device_kv_cache=True,
        )

        self.assertEqual(budget.npu_limit_blocks, 125)
        self.assertEqual(budget.final_num_blocks, 125)
        self.assertEqual(budget.planned_device_bytes, 125 * total_page_size)
        self.assertEqual(budget.limiting_factor, "npu")

    def test_non_positive_capacity_produces_zero_blocks(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        for available_device_memory, dram_limit, limiting_factor in (
            (-1, alignment_reserve + 1000 * 2048, "npu"),
            (1000 * 512, alignment_reserve - 1, "dram"),
        ):
            with self.subTest(limiting_factor=limiting_factor):
                budget = plan_sparse_kv_offload_memory(
                    kv_cache_spec=specs,
                    vllm_config=vllm_config,
                    available_device_memory_bytes=available_device_memory,
                    dram_limit_bytes=dram_limit,
                    keep_device_kv_cache=False,
                )
                self.assertEqual(budget.final_num_blocks, 0)
                self.assertEqual(budget.final_planner_bytes, 0)
                self.assertEqual(budget.limiting_factor, limiting_factor)

    def test_memory_plan_rejects_invalid_spec_layouts(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()
        invalid_cases = (
            ({"device.0": specs["device.0"]}, "at least one host"),
            ({"host.0": specs["host.0"]}, "at least one device"),
            (
                {
                    **specs,
                    "device.1": _FakeKVCacheSpec(
                        page_size_bytes=512,
                        max_blocks_per_request=100,
                        store_on_host=False,
                        block_size=64,
                    ),
                },
                "one shared block size",
            ),
        )

        for invalid_specs, message in invalid_cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                plan_sparse_kv_offload_memory(
                    kv_cache_spec=invalid_specs,
                    vllm_config=vllm_config,
                    available_device_memory_bytes=1000 * 512,
                    dram_limit_bytes=alignment_reserve + 1000 * 2048,
                    keep_device_kv_cache=False,
                )

    def test_cpu_pool_size_includes_per_layer_alignment_reserve(self):
        specs, _, alignment_reserve = _make_memory_plan_inputs()
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=[name],
                    kv_cache_spec=spec,
                )
                for name, spec in specs.items()
            ],
        )

        self.assertEqual(
            get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config),
            200 * 2048 + alignment_reserve,
        )

    def test_cpu_pool_size_supports_uniform_specs(self):
        specs, _, alignment_reserve = _make_memory_plan_inputs()
        uniform_specs = UniformTypeKVCacheSpecs(
            block_size=128,
            kv_cache_specs=specs,
        )
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=list(specs),
                    kv_cache_spec=uniform_specs,
                )
            ],
        )

        self.assertEqual(
            get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config),
            200 * 2048 + alignment_reserve,
        )

    def test_cpu_pool_size_rejects_missing_host_specs(self):
        specs, _, _ = _make_memory_plan_inputs()
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["device.0"],
                    kv_cache_spec=specs["device.0"],
                )
            ],
        )

        with self.assertRaisesRegex(ValueError, "host-resident"):
            get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config)

    def _make_manager_init_inputs(self, dram_size_per_dp_gb=1):
        spec = _FakeKVCacheSpec(
            page_size_bytes=1024,
            max_blocks_per_request=100,
            store_on_host=True,
        )
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[SimpleNamespace(layer_names=["host.0"], kv_cache_spec=spec)],
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                get_num_layers=MagicMock(return_value=1),
                max_model_len=128,
                enforce_eager=True,
            ),
            parallel_config=SimpleNamespace(data_parallel_rank=0),
            scheduler_config=SimpleNamespace(
                max_num_seqs=1,
                max_num_batched_tokens=1,
            ),
            speculative_config=None,
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"memfabric_transfer_protocol": "device_urma"},
            ),
        )
        offload_config = SimpleNamespace(
            topk_buffer_size=1,
            topk=1,
            use_fused_overlap=False,
            enable_layer_prefetch=False,
            enable_early_plan_transfer=False,
            enable_plan_request_miss_counts=False,
            enable_ordered_plan_input=False,
            reuse_resident_kv=True,
            enable_decode_metadata_reuse=False,
            plan_owner_transfer_aiv_blocks=64,
            a5_host_pool_scope="tp_shared",
            a5_shared_pool_port_base=18500,
            dram_size_per_dp_GB=dram_size_per_dp_gb,
        )
        return vllm_config, kv_cache_config, offload_config

    def test_manager_initializes_offload_with_planned_pool_size(self):
        vllm_config, kv_cache_config, offload_config = self._make_manager_init_inputs()
        planned_pool_size = 4096
        for rank, expected_alloc_size in ((0, planned_pool_size), (1, 0)):
            with self.subTest(rank=rank):
                offload_backend = SimpleNamespace(
                    OffloadConfig=lambda: SimpleNamespace(),
                    Scene=SimpleNamespace(SHARED="shared"),
                    initialize=MagicMock(return_value=0),
                    OFFLOAD_FLAG_ACL_SHARED_HOST=2,
                    get_dva=lambda addr: addr,
                )
                tp_group = SimpleNamespace(barrier=MagicMock())

                with (
                    patch.object(
                        manager_module,
                        "get_tensor_model_parallel_rank",
                        return_value=rank,
                    ),
                    patch.object(
                        manager_module,
                        "get_tensor_model_parallel_world_size",
                        return_value=2,
                    ),
                    patch.object(
                        manager_module,
                        "get_tp_group",
                        return_value=tp_group,
                    ),
                    patch.object(
                        manager_module,
                        "get_sparse_kv_offload_cpu_pool_size_bytes",
                        return_value=planned_pool_size,
                    ),
                    patch.object(
                        manager_module,
                        "offload",
                        offload_backend,
                        create=True,
                    ),
                    patch.object(
                        manager_module.torch,
                        "zeros",
                        return_value=MagicMock(),
                    ),
                    patch.object(
                        manager_module.torch,
                        "empty",
                        return_value=MagicMock(),
                    ),
                    patch.object(manager_module, "_sparse_kv_ops", return_value=MagicMock()),
                ):
                    SparseKVOffloadManager(
                        vllm_config,
                        kv_cache_config,
                        offload_config,
                    )

                initialized_config = offload_backend.initialize.call_args.args[0]
                self.assertEqual(
                    initialized_config.reserve_size,
                    planned_pool_size,
                )
                self.assertEqual(
                    initialized_config.alloc_size,
                    expected_alloc_size,
                )
                self.assertEqual(initialized_config.world_size, 2)
                self.assertEqual(initialized_config.rank_id, rank)
                tp_group.barrier.assert_called_once_with()

    def test_manager_rejects_pool_larger_than_dram_limit(self):
        vllm_config, kv_cache_config, offload_config = self._make_manager_init_inputs()
        offload_backend = SimpleNamespace(
            OffloadConfig=MagicMock(),
            Scene=SimpleNamespace(SHARED="shared"),
            initialize=MagicMock(return_value=0),
        )

        with (
            patch.object(
                manager_module,
                "get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch.object(
                manager_module,
                "get_tensor_model_parallel_world_size",
                return_value=1,
            ),
            patch.object(
                manager_module,
                "get_tp_group",
                return_value=SimpleNamespace(),
            ),
            patch.object(
                manager_module,
                "get_sparse_kv_offload_cpu_pool_size_bytes",
                return_value=(1 << 30) + 1,
            ),
            patch.object(manager_module, "offload", offload_backend, create=True),
            patch.object(manager_module.torch, "zeros", return_value=MagicMock()),
            patch.object(manager_module.torch, "empty", return_value=MagicMock()),
            patch.object(manager_module, "_sparse_kv_ops", return_value=MagicMock()),
            self.assertRaisesRegex(ValueError, "exceeds DRAM limit"),
        ):
            SparseKVOffloadManager(
                vllm_config,
                kv_cache_config,
                offload_config,
            )

        offload_backend.OffloadConfig.assert_not_called()
        offload_backend.initialize.assert_not_called()


class TestJointPlanTopkBufferAllocation(unittest.TestCase):
    @staticmethod
    def _make_configs(
        *,
        num_spec_tokens=3,
        max_num_seqs=14,
        max_num_batched_tokens=512,
        topk_buffer_size=8192,
        topk=2048,
        max_model_len=350000,
        use_fused_overlap=False,
    ):
        vllm_config = SimpleNamespace(
            speculative_config=(
                None if num_spec_tokens == 0 else SimpleNamespace(num_speculative_tokens=num_spec_tokens)
            ),
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
            ),
            model_config=SimpleNamespace(
                max_model_len=max_model_len,
                hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
            ),
        )
        offload_config = SimpleNamespace(
            topk_buffer_size=topk_buffer_size,
            topk=topk,
            use_fused_overlap=use_fused_overlap,
        )
        return vllm_config, offload_config

    def test_joint_plan_allocates_one_resident_row_per_request(self):
        for num_spec_tokens, capacity, max_num_seqs in ((3, 8192, 14), (7, 16384, 8), (1, 4096, 16)):
            with self.subTest(num_spec_tokens=num_spec_tokens):
                vllm_config, offload_config = self._make_configs(
                    num_spec_tokens=num_spec_tokens,
                    topk_buffer_size=capacity,
                    max_num_seqs=max_num_seqs,
                )
                self.assertTrue(
                    uses_sparse_kv_plan(vllm_config, offload_config, device_type=AscendDeviceType.A5)
                )
                self.assertEqual(
                    get_kv_offload_topk_buffer_rows(vllm_config, offload_config, device_type=AscendDeviceType.A5),
                    max_num_seqs,
                )

    def test_non_joint_plan_keeps_per_token_row_count(self):
        vllm_config, offload_config = self._make_configs(num_spec_tokens=3, topk_buffer_size=8192, max_num_seqs=14)
        self.assertEqual(
            get_kv_offload_topk_buffer_rows(vllm_config, offload_config, device_type=AscendDeviceType.A3),
            56,
        )

        _, overlap_config = self._make_configs(
            num_spec_tokens=3, topk_buffer_size=8192, max_num_seqs=14, use_fused_overlap=True
        )
        self.assertEqual(
            get_kv_offload_topk_buffer_rows(vllm_config, overlap_config, device_type=AscendDeviceType.A5),
            56,
        )

        _, mismatched_cap = self._make_configs(num_spec_tokens=3, topk_buffer_size=4096, max_num_seqs=14)
        self.assertEqual(
            get_kv_offload_topk_buffer_rows(vllm_config, mismatched_cap, device_type=AscendDeviceType.A5),
            56,
        )

    def test_allocate_topk_buffer_pair_uses_request_rows_for_joint_plan(self):
        vllm_config, offload_config = self._make_configs(num_spec_tokens=3, topk_buffer_size=8192, max_num_seqs=4)
        real_empty = manager_module.torch.empty

        def cpu_empty(size, *, dtype=None, device=None):
            del device
            return real_empty(size, dtype=dtype, device="cpu")

        with (
            patch.object(manager_module, "get_ascend_device_type", return_value=AscendDeviceType.A5),
            patch.object(manager_module.torch, "empty", side_effect=cpu_empty),
        ):
            buf_k, buf_v = allocate_kv_offload_topk_buffer_pair(vllm_config, offload_config)

        self.assertEqual(tuple(buf_k.shape), (4, 8192, 1, 512))
        self.assertEqual(tuple(buf_v.shape), (4, 8192, 1, 64))


if __name__ == "__main__":
    unittest.main()
