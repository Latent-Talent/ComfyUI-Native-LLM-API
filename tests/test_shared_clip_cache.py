"""Stock CLIPLoader and Native LLM API share model weights in either order."""
import gc
import importlib.util
import pathlib
import json
import struct
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_test_clip_cache", ROOT / "shared_clip_cache.py")
cache_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache_module)


class FakeClip:
    def __init__(self, model):
        self.cond_stage_model = model
        self.tokenizer = object()
        self.tokenizer_options = {}
        self.patcher = types.SimpleNamespace(model=model)

    def clone(self):
        result = FakeClip(self.cond_stage_model)
        result.tokenizer = self.tokenizer
        result.tokenizer_options = self.tokenizer_options.copy()
        return result


class TestSharedCLIPCache(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.ckpt = pathlib.Path(self.tempdir.name, "qwen.safetensors")
        self.ckpt.write_bytes(b"stub")
        self.emb = pathlib.Path(self.tempdir.name, "embeddings")
        self.emb.mkdir()
        self.cache = cache_module.SharedClipCache()
        self.load_count = 0

        def load_clip(ckpt_paths, embedding_directory=None, clip_type="stable_diffusion",
                      model_options={}, disable_dynamic=False):
            self.load_count += 1
            return FakeClip(model=object())

        self.sd_module = types.SimpleNamespace(load_clip=load_clip)
        self.assertTrue(self.cache.install(self.sd_module))

    def clip(self, *, path=None, clip_type="stable_diffusion", model_options=None,
             disable_dynamic=False):
        return self.sd_module.load_clip(
            ckpt_paths=[str(path or self.ckpt)],
            embedding_directory=[str(self.emb)],
            clip_type=clip_type,
            model_options=model_options or {},
            disable_dynamic=disable_dynamic,
        )

    def test_regular_clip_first_then_api_uses_same_model_weights(self):
        ordinary_workflow_clip = self.clip()
        api_clip = self.clip()
        self.assertEqual(self.load_count, 1)
        self.assertIsNot(ordinary_workflow_clip, api_clip)
        self.assertIs(ordinary_workflow_clip.cond_stage_model, api_clip.cond_stage_model)
        self.assertIs(ordinary_workflow_clip.patcher.model, api_clip.patcher.model)
        api_clip.tokenizer_options["api_only"] = True
        self.assertNotIn("api_only", ordinary_workflow_clip.tokenizer_options)

    def test_api_first_then_regular_clip_reuses(self):
        api_clip = self.clip()
        regular_workflow_clip = self.clip()
        self.assertEqual(self.load_count, 1)
        self.assertIs(api_clip.cond_stage_model, regular_workflow_clip.cond_stage_model)

    def test_comfyui_prunes_previous_workflow_but_model_still_reused(self):
        first = self.clip()
        model = first.cond_stage_model
        del first
        gc.collect()
        second = self.clip()
        self.assertEqual(self.load_count, 1)
        self.assertIs(second.cond_stage_model, model)
        self.assertTrue(self.cache.stats()["hot_clip_retained"])

    def test_explicit_clear_releases_retained_model(self):
        first = self.clip()
        del first
        gc.collect()
        self.cache.clear()
        self.assertFalse(self.cache.stats()["hot_clip_retained"])
        new_model = self.clip()
        self.assertEqual(self.load_count, 2)
        self.assertIsNotNone(new_model)

    def test_comfyui_unload_releases_cached_clips(self):
        events = []
        model_management = types.SimpleNamespace(
            unload_all_models=lambda: events.append("unloaded"),
        )
        self.assertTrue(self.cache.install_unload_hook(model_management))
        self.assertFalse(self.cache.install_unload_hook(model_management))
        clip = self.clip()
        self.assertTrue(self.cache.stats()["hot_clip_retained"])
        model_management.unload_all_models()
        self.assertEqual(events, ["unloaded"])
        self.assertFalse(self.cache.stats()["hot_clip_retained"])
        self.assertTrue(self.cache.stats()["unload_hook_installed"])
        # The UI workflow still owns its CLIP and is never invalidated by
        # dropping the API's private cache reference.
        self.assertIsNotNone(clip.cond_stage_model)

    def test_auto_type_detects_matching_comfyui_clip_by_checkpoint(self):
        loaded = self.clip(clip_type="minimax")
        found = self.cache.find_live_type_for(str(self.ckpt), [str(self.emb)])
        self.assertEqual(found, "minimax")
        self.assertIsNone(self.cache.find_live_type_for(
            str(pathlib.Path(self.tempdir.name, "other.safetensors")), [str(self.emb)],
        ))
        self.assertIsNotNone(loaded)

    def test_auto_type_refuses_different_embedding_directory(self):
        loaded = self.clip(clip_type="minimax")
        other = pathlib.Path(self.tempdir.name, "other_embeddings")
        other.mkdir()
        self.assertIsNone(self.cache.find_live_type_for(str(self.ckpt), [str(other)]))
        self.assertIsNotNone(loaded)

    def test_qwen38_27b_shares_across_minimax_and_stable_diffusion(self):
        header = {
            "model.language_model.layers.0.linear_attn.A_log": {
                "dtype": "F32", "shape": [32, 5120], "data_offsets": [0, 655360],
            },
            "model.language_model.layers.0.input_layernorm.weight": {
                "dtype": "BF16", "shape": [5120], "data_offsets": [655360, 665600],
            },
        }
        raw = json.dumps(header).encode("utf-8")
        self.ckpt.write_bytes(struct.pack("<Q", len(raw)) + raw)
        # The regular CLIPLoader and the API load the same detected Qwen
        # architecture even when their visible type selectors differ.
        node_clip = self.clip(clip_type="minimax")
        api_clip = self.clip(clip_type="stable_diffusion")
        self.assertEqual(self.load_count, 1)
        self.assertIs(node_clip.cond_stage_model, api_clip.cond_stage_model)
        self.assertEqual(self.cache.find_live_type_for(
            str(self.ckpt), [str(self.emb)]), "minimax")

    def test_other_architectures_keep_strict_type_separation(self):
        first = self.clip(clip_type="minimax")
        second = self.clip(clip_type="stable_diffusion")
        self.assertEqual(self.load_count, 2)
        self.assertIsNot(first.cond_stage_model, second.cond_stage_model)

    def test_loader_type_must_match(self):
        first = self.clip()
        second = self.clip(clip_type="qwen_image")
        self.assertEqual(self.load_count, 2)
        self.assertIsNot(first.cond_stage_model, second.cond_stage_model)

    def test_cpu_and_default_device_not_shared(self):
        a = self.clip()
        b = self.clip(model_options={"load_device": "cpu", "offload_device": "cpu"})
        self.assertIsNot(a.cond_stage_model, b.cond_stage_model)
        self.assertEqual(self.load_count, 2)

    def test_unrecognized_model_options_bypass_cache(self):
        first = self.clip(model_options={"custom_operations": object()})
        second = self.clip(model_options={"custom_operations": object()})
        self.assertEqual(self.load_count, 2)
        self.assertIsNot(first.cond_stage_model, second.cond_stage_model)

    def test_nondynamic_models_bypass_cache(self):
        self.clip(disable_dynamic=True)
        self.clip(disable_dynamic=True)
        self.assertEqual(self.load_count, 2)

    def test_file_changes_invalidate_cache(self):
        first = self.clip()
        self.ckpt.write_bytes(b"modified checkpoint")
        second = self.clip()
        self.assertEqual(self.load_count, 2)
        self.assertIsNot(first.cond_stage_model, second.cond_stage_model)

    def test_idempotent_install(self):
        self.assertFalse(self.cache.install(self.sd_module))
        a = self.clip()
        b = self.clip()
        self.assertEqual(self.load_count, 1)
        self.assertIs(a.cond_stage_model, b.cond_stage_model)

    def test_stats_expose_no_paths_or_model_content(self):
        self.clip()
        status = self.cache.stats()
        self.assertEqual(status["loaded"], 1)
        self.assertEqual(status["reused"], 0)
        self.assertTrue(status["installed"])
        self.assertNotIn(str(self.ckpt), str(status))

    def test_optional_native_loader_runs_only_on_first_cache_miss(self):
        called = []
        def optional_loader(args):
            called.append(tuple(args["ckpt_paths"]))
            return FakeClip(object())
        self.cache.register_custom_loader(optional_loader)
        a = self.clip()
        b = self.clip()
        self.assertEqual(len(called), 1)
        self.assertEqual(self.load_count, 0)
        self.assertIs(a.cond_stage_model, b.cond_stage_model)
        self.assertTrue(self.cache.stats()["installed"])

    def test_optional_loader_returns_none_and_standard_load_still_works(self):
        calls = []
        def qwen4_only(args):
            calls.append(args["ckpt_paths"])
            return None
        self.cache.register_custom_loader(qwen4_only)
        ordinary = self.clip()
        subsequent = self.clip()
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.load_count, 1)
        self.assertIs(ordinary.cond_stage_model, subsequent.cond_stage_model)

    def test_optional_loader_propagates_errors_without_caching_failure(self):
        def failing_loader(args):
            raise RuntimeError("Qwen4 detected; implementation pending")
        self.cache.register_custom_loader(failing_loader)
        with self.assertRaisesRegex(RuntimeError, "Qwen4 detected"):
            self.clip()
        self.assertEqual(self.load_count, 0)
        self.assertFalse(self.cache.stats()["hot_clip_retained"])

    def test_optional_loader_validates_callable_and_does_not_double_register(self):
        def first(args):
            return None
        def second(args):
            return None
        self.cache.register_custom_loader(first)
        self.cache.register_custom_loader(first)
        with self.assertRaisesRegex(TypeError, "callable"):
            self.cache.register_custom_loader(None)
        with self.assertRaisesRegex(RuntimeError, "already registered"):
            self.cache.register_custom_loader(second)

    def test_comfyui_api_uses_standard_loader_for_sharing(self):
        source = (ROOT / "api.py").read_text()
        startup = (ROOT / "__init__.py").read_text()
        self.assertIn('"class_type": "CLIPLoader"', source)
        self.assertIn('shared_clip_cache.install()', startup)
        self.assertIn('shared_clip_cache.clear()', source)


if __name__ == "__main__":
    unittest.main()
