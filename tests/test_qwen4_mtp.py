"""MTP verification contract (CPU, no ComfyUI import required)."""
import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch not installed")
class MTPTests(unittest.TestCase):
    def test_pair_rollback_and_accept(self):
        from qwen4.mtp import verify_pair
        class Cache:
            def __init__(self):
                self.tokens = [1, 2]
                self.recorded = False
            def activate_past_recording(self, recurrent_states_to_keep):
                self.recorded = recurrent_states_to_keep == 1
            def crop(self, n):
                if n:
                    self.tokens = self.tokens[:n]
                self.recorded = False
        for actual, expected in ((4, [1, 2, 3, 4]), (5, [1, 2, 3])):
            cache = Cache()
            def forward(ids):
                self.assertTrue(cache.recorded)
                cache.tokens.extend(ids)
                return "target output"
            def sample(out, i):
                self.assertEqual(out, "target output")
                self.assertEqual(i, 0)
                return actual
            chosen, accepted, _ = verify_pair(cache, forward, 3, 4, sample)
            self.assertEqual(chosen, actual)
            self.assertEqual(accepted, actual == 4)
            self.assertEqual(cache.tokens, expected)

    def test_capture_is_request_local(self):
        from qwen4.mtp import capture_wide
        from torch import nn
        model = nn.Module()
        model.hyper_connection_mixer = nn.Identity()
        with capture_wide(model) as capture:
            x = torch.randn(1, 2, 8)
            model.hyper_connection_mixer(x)
            self.assertIs(capture[0], x)
        self.assertEqual(capture, [])
        self.assertEqual(len(model.hyper_connection_mixer._forward_pre_hooks), 0)
