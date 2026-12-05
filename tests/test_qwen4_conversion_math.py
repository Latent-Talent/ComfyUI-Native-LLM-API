"""Numerical and serialization tests, run when torch is available."""
import tempfile
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

from qwen4.convert_w3a8 import StreamWriter, read_header, chunk_error_sums, _relative_errors


@unittest.skipIf(torch is None, "PyTorch not installed")
class ConversionMathTests(unittest.TestCase):
    def test_chunk_reduction(self):
        rng = torch.Generator().manual_seed(1)
        w = torch.randn((1024, 128), generator=rng)
        q = (w * 32).round() / 32
        se, sw = chunk_error_sums(w, q)
        self.assertAlmostEqual(se / (q - w).square().sum(dtype=torch.float64).item(), 1., places=5)
        self.assertAlmostEqual(sw / w.square().sum(dtype=torch.float64).item(), 1., places=5)

    def test_per_expert_errors(self):
        w = torch.tensor([[[1., 2.]], [[3., 4.]]])
        q = torch.tensor([[[1., 2.]], [[0., 0.]]])
        self.assertEqual(_relative_errors(w, q, 2), [0., 100.])

    def test_stream_stacked_slices(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test"
            parts = [torch.arange(8, dtype=torch.int8).reshape(2, 4), torch.ones(2, 4, dtype=torch.int8)]
            writer = StreamWriter(p, 1)
            writer.tensor_chunks("bank", parts)
            writer.finish()
            writer.verify_payload()
            offset, header = read_header(p)
            self.assertEqual(header["bank"]["shape"], [2, 2, 4])
            with p.open("rb") as f:
                f.seek(offset)
                self.assertEqual(f.read(), torch.stack(parts).numpy().tobytes())
