"""Pure-stdlib Qwen4 detection and safe CLIPLoader interception tests."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from qwen4.checkpoint import probe, main as probe_main
from qwen4.loader import Qwen4ImplementationPending, maybe_load


def make_safetensors(path, tensors):
    """Write header-only safetensors to prove detection never reads weights."""
    mapping = {
        name: {"dtype": "BF16", "shape": list(shape), "data_offsets": [0, 2]}
        for name, shape in tensors.items()
    }
    contents = json.dumps(mapping, separators=(",", ":")).encode("utf-8")
    Path(path).write_bytes(struct.pack("<Q", len(contents)) + contents + b"\0\0")


def qwen4_keys(prefix="model.language_model."):
    layer0 = prefix + "layers.0."
    layer1 = prefix + "layers.1."
    layer3 = prefix + "layers.3."
    layer39 = prefix + "layers.39."
    return {
        prefix + "embed_tokens.weight": (248320, 2048),
        layer0 + "attn_hyper_connection.input_mix_weight_down.weight": (256, 8192),
        layer0 + "attn_hyper_connection.hc_norm.weight": (8192,),
        layer0 + "mlp_hyper_connection.input_mix_weight_up.weight": (8192, 256),
        layer0 + "linear_attn.A_log": (32,),
        layer0 + "mlp.experts.gate_up_proj": (256, 1024, 2048),
        layer1 + "ple.ple_embedding.ngram_embedding.shard_0.weight": (800, 128),
        layer3 + "self_attn.indexer.index_qk_proj.weight": (640, 2048),
        layer39 + "self_attn.indexer.index_qk_proj.weight": (640, 2048),
        "model.visual.patch_embed.proj.weight": (1152, 3, 2, 16, 16),
        "mtp.layers.0.mlp.experts.gate_up_proj": (256, 1024, 2048),
    }


def official_config():
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "hc_count": 4,
            "ple_layer_ids": [2],
            "split_ngram_parts": 128,
            "indexer_budget": 2048,
            "mtp_num_hidden_layers": 1,
            "layer_types": ["linear_attention"] * 39 + ["full_attention"],
        },
    }


class Qwen4CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def file(self, name, data):
        path = self.folder / name
        make_safetensors(path, data)
        return str(path)

    def test_actual_qwen4_marker_combination_recognizes_full_checkpoint(self):
        path = self.file("checkpoint.safetensors", qwen4_keys())
        ckpt = probe([path])
        self.assertIsNotNone(ckpt)
        self.assertEqual(ckpt.architecture, "qwen4_moe")
        self.assertEqual(ckpt.hidden_size, 2048)
        self.assertEqual(ckpt.vocab_size, 248320)
        self.assertEqual(ckpt.num_hidden_layers, 40)
        self.assertEqual(ckpt.hc_count, 4)
        self.assertEqual(ckpt.ple_layer_ids, (2,))
        self.assertTrue(ckpt.has_vision)
        self.assertTrue(ckpt.has_mtp)
        self.assertTrue(ckpt.has_sparse_attention)
        self.assertEqual(ckpt.config_source, "tensor_shapes")
        self.assertEqual(ckpt.tensor_count, len(qwen4_keys()))
        self.assertEqual(probe_main([path]), 0)

    def test_local_config_extracts_moe_and_sparse_settings(self):
        path = self.file("converted-w3a8.safetensors", qwen4_keys())
        (self.folder / "config.json").write_text(json.dumps(official_config()), "utf-8")
        ckpt = probe([path])
        self.assertIsNotNone(ckpt)
        self.assertEqual(ckpt.num_experts, 256)
        self.assertEqual(ckpt.num_experts_per_tok, 8)
        self.assertEqual(ckpt.hc_count, 4)
        self.assertEqual(ckpt.config_source, "sidecar")
        self.assertEqual(ckpt.config["indexer_budget"], 2048)

    def test_conversion_may_pack_expert_weights_but_keep_other_model_markers(self):
        keys = qwen4_keys()
        del keys["model.language_model.layers.0.mlp.experts.gate_up_proj"]
        keys["model.language_model.layers.0.mlp.experts.gate_up_proj.qweight"] = (256, 512)
        # Keep the separate unquantized router and residual path signatures.
        path = self.file("converted.safetensors", keys)
        self.assertEqual(probe([path]).architecture, "qwen4_moe")

    def test_packed_hyperconnection_weights_keep_architecture_identification(self):
        original = qwen4_keys()
        quantized = {}
        for name, shape in original.items():
            if "hyper_connection." in name and name.endswith(".weight"):
                quantized[name[:-7] + ".qweight"] = (128,)
            else:
                quantized[name] = shape
        path = self.file("qwen4-w3a8.safetensors", quantized)
        self.assertEqual(probe([path]).architecture, "qwen4_moe")

    def test_mismatched_qwen4_sidecar_is_ignored(self):
        path = self.file("qwen4.safetensors", qwen4_keys())
        wrong = official_config()
        wrong["text_config"]["hidden_size"] = 4096
        (self.folder / "config.json").write_text(json.dumps(wrong), "utf-8")
        ckpt = probe([path])
        self.assertEqual(ckpt.hidden_size, 2048)
        self.assertEqual(ckpt.config_source, "tensor_shapes")
        self.assertIsNone(ckpt.num_experts)

    def test_real_qwen3_8_signature_is_not_qwen4(self):
        keys = {
            "model.language_model.layers.0.linear_attn.A_log": (32,),
            "model.language_model.layers.0.input_layernorm.weight": (5120,),
            "model.language_model.embed_tokens.weight": (248320, 5120),
            "model.language_model.layers.0.mlp.gate_proj.weight": (17408, 5120),
        }
        path = self.file("qwen4-pretend.safetensors", keys)
        self.assertIsNone(probe([path]))
        self.assertIsNone(maybe_load({"ckpt_paths": [path]}))

    def test_filename_or_sidecar_alone_never_classifies_model(self):
        path = self.file("qwen4.safetensors", {
            "model.language_model.embed_tokens.weight": (248320, 2048)
        })
        (self.folder / "config.json").write_text(json.dumps(official_config()), "utf-8")
        self.assertIsNone(probe([path]))

    def test_partial_signature_is_not_enough(self):
        keys = qwen4_keys()
        keys = {key: value for key, value in keys.items()
                if ".mlp_hyper_connection." not in key}
        path = self.file("part.safetensors", keys)
        self.assertIsNone(probe([path]))

    def test_assembled_multiple_shards_detects_without_loading_weights(self):
        keys = qwen4_keys()
        items = list(keys.items())
        path_a = self.file("shard-00001.safetensors", dict(items[:5]))
        path_b = self.file("shard-00002.safetensors", dict(items[5:]))
        ckpt = probe([path_a, path_b])
        self.assertIsNotNone(ckpt)
        self.assertEqual(ckpt.num_hidden_layers, 40)
        self.assertEqual(ckpt.tensor_count, len(keys))
        # One shard alone is not guaranteed to distinguish the architecture.
        self.assertIsNone(probe([path_b]))

    def test_conflicting_shard_keys_are_rejected(self):
        keys = qwen4_keys()
        path_a = self.file("first.safetensors", keys)
        path_b = self.file("second.safetensors", keys)
        self.assertIsNone(probe([path_a, path_b]))

    def test_invalid_header_and_non_safetensors_are_ignored(self):
        broken = self.folder / "bad.safetensors"
        broken.write_bytes(struct.pack("<Q", 10**10) + b"nonsense")
        self.assertIsNone(probe([str(broken)]))
        wrong = self.folder / "weights.gguf"
        wrong.write_bytes(b"GGUF")
        self.assertIsNone(probe([str(wrong)]))
        self.assertIsNone(probe([]))
        self.assertIsNone(probe(None))

    def test_dispatcher_explicitly_refuses_until_model_is_implemented(self):
        path = self.file("qwen4.safetensors", qwen4_keys())
        with self.assertRaisesRegex(Qwen4ImplementationPending, "Qwen4 checkpoint recognized"):
            maybe_load({"ckpt_paths": [path]})

    def test_config_missing_or_mismatched_keeps_tensor_detection(self):
        path = self.file("qwen4.safetensors", qwen4_keys())
        config = official_config()
        config["model_type"] = "qwen3_5"
        (self.folder / "config.json").write_text(json.dumps(config), "utf-8")
        ckpt = probe([path])
        self.assertIsNotNone(ckpt)
        self.assertEqual(ckpt.config_source, "tensor_shapes")
        self.assertEqual(ckpt.hc_count, 4)


if __name__ == "__main__":
    unittest.main()
