"""CPU-only converter policy and streamed safetensors tests."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from qwen4.convert_w3a8 import classify, read_header, StreamWriter

PREFIX = "model.language_model.layers.0."


class ConverterTests(unittest.TestCase):
    def test_expert_and_linear_policy(self):
        for name in ("gate_up_proj", "down_proj"):
            self.assertEqual(classify(PREFIX + "mlp.experts." + name,
                                      (256, 1024, 2048), "BF16"), "expert-w3a8")
        self.assertEqual(classify(PREFIX + "self_attn.q_proj.weight",
                                  (2048, 2048), "BF16"), "linear-w3a8")
        self.assertEqual(classify(PREFIX + "self_attn.q_proj.weight",
                                  (2048, 1000), "BF16"), "copy")

    def test_preservation(self):
        names = ["model.visual.blocks.0.attn.q_proj.weight",
                 "mtp.layers.0.mlp.experts.gate_up_proj",
                 PREFIX + "mlp.gate.weight",
                 PREFIX + "attn_hyper_connection.input_mix_weight_down.weight",
                 PREFIX + "self_attn.indexer.index_qk_proj.weight",
                 PREFIX + "linear_attn.A_log", "lm_head.weight"]
        for name in names:
            for shape in [(256, 1024, 2048), (2048, 2048)]:
                self.assertEqual(classify(name, shape, "BF16", True), "copy")

    def test_embedding_opt_in(self):
        for name in ["model.language_model.embed_tokens.weight",
                     PREFIX + "ple.ple_embedding.ngram_embedding.shard_0.weight"]:
            self.assertEqual(classify(name, (10000, 128), "BF16"), "copy")
            self.assertEqual(classify(name, (10000, 128), "BF16", True), "embedding-int8")
        self.assertEqual(classify("model.visual.embed_tokens.weight",
                                  (10000, 128), "BF16", True), "copy")

    def test_writer_copies_exact_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dst = (Path(folder) / name for name in ("src.safetensors", "dst.safetensors"))
            meta = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}
            header = json.dumps({"mtp.weight": meta}).encode()
            payload = bytes(range(8))
            src.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            base, data = read_header(src)
            writer = StreamWriter(dst, 1)
            writer.copy(src, base, "mtp.weight", data["mtp.weight"])
            writer.finish()
            offset, result = read_header(dst)
            self.assertEqual(result, data)
            with dst.open("rb") as f:
                f.seek(offset)
                self.assertEqual(f.read(), payload)

    def test_invalid_range_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.safetensors"
            header = json.dumps({"bad": {"dtype": "BF16", "shape": [5],
                                         "data_offsets": [0, 2]}}).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"xx")
            with self.assertRaises(ValueError):
                read_header(path)


if __name__ == "__main__":
    unittest.main()
