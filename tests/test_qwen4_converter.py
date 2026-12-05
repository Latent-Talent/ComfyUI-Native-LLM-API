"""CPU-only converter policy and streamed safetensors tests."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from qwen4.convert_w3a8 import (classify, read_header, StreamWriter, fallback_modes,
                                native_bank_prefix, estimate_plan, validate_bank)
from qwen4.converter_node import model_paths
from qwen4.bundle import write_bundle, PREFIX as BUNDLE_PREFIX, MANIFEST
from qwen4.resume import save_journal, load_journal, destination_lock, stage_path

PREFIX = "model.language_model.layers.0."


class ConverterTests(unittest.TestCase):
    def test_expert_and_linear_policy(self):
        for name in ("gate_up_proj", "down_proj"):
            self.assertEqual(classify(PREFIX + "mlp.experts." + name,
                                      (256, 1024, 2048), "BF16"), "expert-w3a8")
        self.assertEqual(classify(PREFIX + "self_attn.q_proj.weight",
                                  (2048, 2048), "BF16"), "linear-int8")
        self.assertEqual(classify(PREFIX + "self_attn.q_proj.weight",
                                  (2048, 1000), "BF16"), "copy")

    def test_mtp_opt_in_and_fallback(self):
        name = "mtp.layers.0.mlp.experts.gate_up_proj"
        self.assertEqual(classify(name, (256, 1024, 2048), "BF16"), "copy")
        self.assertEqual(classify(name, (256, 1024, 2048), "BF16", True, True), "expert-w4a8")
        self.assertEqual(classify("mtp.layers.0.self_attn.q_proj.weight",
                                  (2048, 2048), "BF16", True, True), "copy")
        self.assertEqual(fallback_modes("expert-w3a8", 20),
                         [("w3a8", 20), ("w4a8", 10), ("int8", 2)])
        self.assertEqual(fallback_modes("expert-w4a8", 5),
                         [("w4a8", 5), ("int8", 2)])
        self.assertEqual(native_bank_prefix("foo.weight", "w3a8"), "foo.qwen4_groups.w3a8")

    def test_estimate(self):
        record = (None, 0, "bank", {"shape": [2, 64, 256], "data_offsets": [0, 65536]}, "expert-w3a8")
        plan = estimate_plan([record])
        self.assertEqual(plan["original_bytes"], 65536)
        self.assertEqual(plan["estimated_bytes"], 2 * 64 * (96 + 16 + 4) + 32)

    def test_native_bank_coverage_and_shared_codebook(self):
        header = {"q": {"shape": [2, 64, 96]}, "rel": {"shape": [2, 64, 16]},
                  "channel": {"shape": [2, 64]}, "cb": {"shape": [8]}}
        entry = {"original_shape": [2, 64, 256], "original_dtype": "BF16",
                 "groups": [{"expert_indices": [0, 1], "precision": "w3a8",
                             "config": {"num_experts": 2},
                             "tensors": {"packed": "q", "weight_s_rel": "rel",
                                         "weight_s_channel": "channel", "weight_codebook": "cb"}}]}
        validate_bank(entry, header)
        header["cb"]["shape"] = [2, 8]
        with self.assertRaises(ValueError):
            validate_bank(entry, header)
        header["cb"]["shape"] = [8]
        entry["groups"][0]["expert_indices"] = [0, 0]
        with self.assertRaises(ValueError):
            validate_bank(entry, header)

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

    def test_adaptive_batch_capacity(self):
        from qwen4.convert_w3a8 import batch_capacity
        self.assertEqual(batch_capacity((256, 1024, 2048), None), 1)
        self.assertEqual(batch_capacity((256, 1024, 2048), 24 << 30), 16)
        self.assertEqual(batch_capacity((256, 1024, 2048), 24 << 30, 4), 4)
        self.assertEqual(batch_capacity((256, 1024, 2048), 128 << 20), 1)
        self.assertEqual(batch_capacity((2, 1024, 2048), 24 << 30), 2)

    def test_output_head_opt_in(self):
        self.assertEqual(classify("lm_head.weight", (248320, 2048), "BF16"), "copy")
        self.assertEqual(classify("lm_head.weight", (248320, 2048), "BF16", True, True, True), "head-int8")
        self.assertEqual(classify("mtp.lm_head.weight", (248320, 2048), "BF16", True, True, True), "copy")

    def test_converter_settings_have_tooltips(self):
        from qwen4.converter_node import Qwen4W3A8Converter
        fields = Qwen4W3A8Converter.INPUT_TYPES()["required"]
        for name, (_, options) in fields.items():
            with self.subTest(setting=name):
                self.assertTrue(options.get("tooltip", "").strip())
        self.assertIn("discard", fields["restart_partial"][1]["tooltip"])

    def test_node_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "LLM"
            root.mkdir()
            src, dst = model_paths(folder, "Qwen4", "Qwen4-W3A8")
            self.assertEqual(src, root / "Qwen4")
            self.assertEqual(dst, root / "Qwen4-W3A8.safetensors")
            with self.assertRaises(ValueError):
                model_paths(folder, "Qwen4", "../escape.safetensors")

    def test_embedded_assets_roundtrip_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "source"
            src.mkdir()
            files = {"config.json": b'{"model_type":"qwen4_moe"}',
                     "tokenizer.json": b'{"vocab":[]}',
                     "preprocessor_config.json": b'{"size":42}'}
            for name, data in files.items():
                (src / name).write_bytes(data)
            dst = Path(folder) / "model.safetensors"
            writer = StreamWriter(dst, 1)
            manifest = {"format": "qwen4-comfy-w3a8-v1"}
            write_bundle(writer, src, manifest)
            writer.finish()
            offset, header = read_header(dst)
            with dst.open("rb") as f:
                for name, data in files.items():
                    a, b = header[BUNDLE_PREFIX + "asset/" + name]["data_offsets"]
                    f.seek(offset + a)
                    self.assertEqual(f.read(b - a), data)
                a, b = header[MANIFEST]["data_offsets"]
                f.seek(offset + a)
                self.assertEqual(json.loads(f.read(b - a)), manifest)

    def test_resume_discards_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            path = stage / "payload"
            writer = StreamWriter(path, 3)
            writer.bytes("first", b"123")
            save_journal(stage, writer, {"copied_count": 1}, 1, "source")
            writer.bytes("unfinished", b"bad")
            writer.close()
            state = load_journal(stage, "source", 3)
            writer = StreamWriter(path, 3, state)
            self.assertEqual(set(writer.checksums), {"first"})
            writer.bytes("second", b"456")
            writer.finish()
            writer.verify_payload()
            _, header = read_header(path)
            self.assertEqual(set(header), {"first", "second"})
            with self.assertRaises(RuntimeError):
                load_journal(stage, "different", 3)
            with path.open("rb+") as f:
                f.seek(8 + writer.reserve)
                f.write(b"x")
            with self.assertRaisesRegex(IOError, "checksum mismatch"):
                writer.verify_payload()

    def test_destination_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder) / "model.safetensors"
            self.assertEqual(stage_path(dst).name, ".model.safetensors.partial")
            with destination_lock(dst):
                with self.assertRaises(RuntimeError):
                    with destination_lock(dst):
                        pass
            with destination_lock(dst):
                pass

    def test_tiktoken_and_inert_source_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "source"
            src.mkdir()
            (src / "config.json").write_text("{}")
            (src / "tiktoken.model").write_bytes(b"vocab")
            (src / "processor_config.json").write_text("{}")
            (src / "tokenization_qwen4.py").write_text("raise Exception('never execute')")
            from qwen4.bundle import asset_files
            self.assertIn("tiktoken.model", asset_files(src))
            self.assertIn("tokenization_qwen4.py", asset_files(src))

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
