# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[5]
SPEC = importlib.util.spec_from_file_location(
    "layer_prefetch", ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/layer_prefetch.py"
)
prefetch = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prefetch
SPEC.loader.exec_module(prefetch)


class LayerPrefetchTest(unittest.TestCase):
    def setUp(self):
        self.names = [f"model.layers.{idx}.self_attn" for idx in (0, 2, 1, 3)]
        self.names.append("model.layers.4.mtp.self_attn")
        self.successors = prefetch.shared_layer_successors(self.names, ("full", "shared", "shared", "full"), 4)
        self.npu = Mock()
        self.npu.Event.side_effect = [Mock() for _ in range(2)]
        self.npu.stream.return_value = nullcontext()
        self.transfer = Mock()
        self.prefetch = prefetch.SparseKVLayerPrefetch(self.successors, self.transfer, self.npu, "npu:0", 32)
        self.pages = Mock()
        self.before_gmm2_event = Mock()

    def test_maps_shared_layers_by_model_order_and_excludes_mtp(self):
        self.assertEqual(self.successors, {0: (0, 2), 2: (1, 1)})
        with self.assertRaisesRegex(ValueError, "complete"):
            prefetch.shared_layer_successors(self.names, ("full", "shared"), 4)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            prefetch.shared_layer_successors(self.names, ("shared", "shared", "shared", "full"), 4)

    def test_launches_only_at_matching_down_and_joins_once(self):
        done = self.prefetch.done_events[2]
        log = []
        self.prefetch.stream.wait_event.side_effect = lambda _event: log.append("side waits")
        self.transfer.side_effect = lambda *_: log.append("copy")
        done.record.side_effect = lambda _stream: log.append("done")
        self.npu.current_stream.return_value.wait_event.side_effect = lambda _event: log.append("main waits")

        self.prefetch.stage(0, self.pages)
        self.prefetch.before_down("model.layers.1.mlp.experts", self.before_gmm2_event)
        self.transfer.assert_not_called()
        self.prefetch.before_down("model.layers.0.mlp.experts", self.before_gmm2_event)
        self.prefetch.before_down("model.layers.0.mlp.experts", self.before_gmm2_event)
        self.transfer.assert_called_once_with(2, self.pages, prefetch.KVTransferMode.HISTORY, 32)
        self.assertTrue(self.prefetch.consume(2, reuse_plan=True))
        self.assertFalse(self.prefetch.consume(2, reuse_plan=True))
        self.before_gmm2_event.record.assert_not_called()
        self.prefetch.stream.wait_event.assert_called_once_with(self.before_gmm2_event)
        self.assertEqual(log, ["side waits", "copy", "done", "main waits"])

    def test_matched_serial_defers_history_to_attention_and_never_uses_a_side_stream(self):
        self.npu.reset_mock()
        control = prefetch.SparseKVLayerPrefetch(self.successors, self.transfer, self.npu, "npu:0", 32, serial=True)
        with control.collect_capture_stats() as stats:
            control.stage(0, self.pages)
            control.before_down("model.layers.0.mlp.experts", self.before_gmm2_event)
            self.transfer.assert_not_called()
            self.assertTrue(control.consume(2, reuse_plan=True))
            self.transfer.assert_called_once_with(2, self.pages, prefetch.KVTransferMode.HISTORY, 32)
            control.stage(2, self.pages)
            self.assertFalse(control.consume(1, reuse_plan=True))
        self.npu.Stream.assert_not_called()
        self.npu.Event.assert_not_called()
        self.npu.current_stream.assert_not_called()
        self.assertEqual((stats.history_copies, stats.serial_partitioned_copies, stats.serial_copies), (0, 1, 1))

    def test_without_down_uses_serial_load_and_can_stage_the_next_edge(self):
        self.prefetch.stage(0, self.pages)
        self.assertFalse(self.prefetch.consume(2, reuse_plan=True))
        self.prefetch.stage(2, self.pages)
        self.prefetch.before_down("model.layers.1.mlp.experts", self.before_gmm2_event)
        self.transfer.assert_called_once_with(1, self.pages, prefetch.KVTransferMode.HISTORY, 32)
        self.assertTrue(self.prefetch.consume(1, reuse_plan=True))
        self.prefetch.stage(1, self.pages)
        self.prefetch.before_down("model.layers.2.mlp.experts", self.before_gmm2_event)
        self.transfer.assert_called_once()

    def test_wrong_consumer_joins_before_rejecting(self):
        self.prefetch.stage(0, self.pages)
        self.prefetch.before_down("model.layers.0.mlp.experts", self.before_gmm2_event)
        with self.assertRaisesRegex(RuntimeError, "different IndexShare consumer"):
            self.prefetch.consume(3, reuse_plan=False)
        self.npu.current_stream.return_value.wait_event.assert_called_once_with(self.prefetch.done_events[2])
        self.assertFalse(self.prefetch.consume(2, reuse_plan=True))

    def test_counts_only_actual_prefetch_and_shared_fallback_in_each_capture(self):
        with self.prefetch.collect_capture_stats() as first:
            self.prefetch.stage(0, self.pages)
            self.prefetch.before_down("model.layers.0.mlp.experts", self.before_gmm2_event)
            self.prefetch.before_down("model.layers.0.mlp.experts", self.before_gmm2_event)
            self.assertTrue(self.prefetch.consume(2, reuse_plan=True))
            self.prefetch.stage(2, self.pages)
            self.assertFalse(self.prefetch.consume(1, reuse_plan=True))
            self.assertFalse(self.prefetch.consume(3, reuse_plan=False))
        self.assertEqual((first.history_copies, first.serial_copies), (1, 1))
        with self.prefetch.collect_capture_stats() as second:
            self.prefetch.stage(0, self.pages)
            self.assertFalse(self.prefetch.consume(2, reuse_plan=True))
        self.assertEqual((second.history_copies, second.serial_copies), (0, 1))
        self.assertIsNone(self.prefetch.capture_stats)


if __name__ == "__main__":
    unittest.main()
