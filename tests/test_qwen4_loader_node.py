"""Workflow loader configuration and isolation tests, no ComfyUI/GPU needed."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen4.loader_settings import validate_settings, resolve_settings, override_mtp
from qwen4.loader_node import Qwen4CLIPLoader, model_names, checkpoint_path


class LoaderSettingsTests(unittest.TestCase):
    def test_default_loader_performance_profile(self):
        import inspect
        fp = types.ModuleType("folder_paths")
        with tempfile.TemporaryDirectory() as tmp:
            fp.models_dir = tmp
            fp.get_filename_list = lambda category: []
            with patch.dict(sys.modules, {"folder_paths": fp}):
                schema = Qwen4CLIPLoader.INPUT_TYPES()
        expected = {
            "vram_mode": "auto", "cache_mode": "preallocated",
            "expert_page_size": 256, "mtp_override": "off",
            "prefill_chunk_size": 1024, "profile_decode": False,
            "expert_execution": "auto", "ple_convolution": "auto",
            "qsa_attention": "sdpa", "layer_prefetch": False,
            "hyper_fusion": True, "ple_batch_lookup": True,
            "profile_prefill": False, "host_embedding_mode": "auto",
            "decode_engine": "graph", "prefill_gemm": "tuned",
            "prefill_row_cache": "normal", "prefill_pipeline": True,
            "prefill_shared_quant": True, "prefill_deltanet": "fla",
            "decode_graph_group_size": 4, "decode_qsa_graph": True, "decode_deltanet": "fla",
            "decode_qsa_precision":"legacy","kernel_tuning":"legacy",
            "decode_fast_sampling":False,"decode_fast_ple":False,
            "decode_shared_quant":"auto","decode_direct":True,
        }
        inputs = {**schema["required"], **schema["optional"]}
        self.assertEqual({k: inputs[k][1]["default"] for k in expected}, expected)
        params = inspect.signature(Qwen4CLIPLoader.load_clip).parameters
        for k in schema["optional"]:
            self.assertEqual(params[k].default, expected[k])
        self.assertEqual(validate_settings(**expected), expected)

    def test_stock_profile_matches_validated_configuration(self):
        from qwen4.loader_settings import stock_performance_settings
        with patch.dict(os.environ,{},clear=True):
            stock=resolve_settings(None,"dynamic")
            self.assertEqual(stock,stock_performance_settings())
            self.assertEqual(resolve_settings(None,"full"),{})
        self.assertEqual(stock["host_embedding_mode"],"auto")
        self.assertEqual(stock["cache_mode"],"preallocated")
        self.assertEqual(stock["expert_page_size"],256)
        self.assertEqual(stock["decode_engine"],"graph")
        self.assertEqual(stock["kernel_tuning"],"robust")
        self.assertEqual(stock["mtp_override"],"node")
        from qwen4.loader_settings import STOCK_MTP_MODE
        self.assertEqual(STOCK_MTP_MODE,"2_graph_ple_stage")
        self.assertTrue(stock["prefill_shared_quant"])
        self.assertTrue(stock["decode_fast_ple"])
        self.assertEqual(validate_settings(**stock),stock)

    def test_stock_auto_mtp_is_request_and_allocator_safe(self):
        from qwen4.loader_settings import stock_auto_mtp,STOCK_MTP_MODE
        common=dict(dynamic=True,device_type="cuda",allocator="native",
                    max_length=256,has_mtp=True,do_sample=False,
                    repetition_penalty=1.,presence_penalty=0.)
        for request in (True,"auto","2",2):
            self.assertEqual(stock_auto_mtp(request,**common)[0],STOCK_MTP_MODE)
            async_opts={**common,"allocator":"cudaMallocAsync"}
            self.assertEqual(stock_auto_mtp(request,**async_opts)[0],STOCK_MTP_MODE)
            for sampled in (False,True):
                self.assertEqual(stock_auto_mtp(request,**{**async_opts,"do_sample":sampled})[0],STOCK_MTP_MODE)
            for opts in (common,async_opts):
                for sampled in (False,True):
                    selected,reason=stock_auto_mtp(request,**{**opts,"media":True,"do_sample":sampled})
                    self.assertEqual(selected,STOCK_MTP_MODE)
                    self.assertIn("multimodal",reason)
            for change in (dict(profiling=True),dict(has_mtp=False),dict(max_length=127),dict(dynamic=False)):
                self.assertEqual(stock_auto_mtp(request,**{**async_opts,**change})[0],"off",change)
            for change in (dict(dynamic=False),dict(device_type="cpu"),
                           dict(allocator="unknown"),
                           dict(max_length=127),dict(has_mtp=False),
                           dict(profiling=True)):
                self.assertEqual(stock_auto_mtp(request,**{**common,**change})[0],"off",change)
            for change in (dict(do_sample=True),dict(repetition_penalty=1.1),
                           dict(presence_penalty=.1),
                           dict(do_sample=True,repetition_penalty=1.05)):
                selected,reason=stock_auto_mtp(request,**{**common,**change})
                self.assertEqual(selected,STOCK_MTP_MODE,change)
                self.assertIn("unvalidated",reason)
        for request in (False,None,"off","2_fla","2_graph_ple_stage","2_graph_ple_deferred_bundle"):
            self.assertEqual(stock_auto_mtp(request,**common)[0],request)
        # The ordinary Generate Text node sends "2"; the API sends "auto".
        # Both must select the same guarded fast path on stock CLIP.
        from qwen4.loader_settings import stock_mtp_requested
        for request in ("2", 2, "auto", True):
            self.assertTrue(stock_mtp_requested(request))
        for request in ("off", False, None, "2_fla", "2_graph_ple_stage"):
            self.assertFalse(stock_mtp_requested(request))
        a,k=override_mtp((False,256,1.,50,.95,0.,1.,42,0.,"auto"),{},STOCK_MTP_MODE)
        self.assertEqual(a[9],STOCK_MTP_MODE)
        self.assertEqual(a[:9],(False,256,1.,50,.95,0.,1.,42,0.))
        self.assertEqual(k,{})

    def test_explicit_settings_override_launch_environment(self):
        wanted = validate_settings("dynamic", "resident", 64, "off", 512, False)
        with patch.dict(os.environ, {"QWEN4_CACHE_MODE": "paged",
                                     "QWEN4_EXPERT_PAGE_SIZE": "8",
                                     "QWEN4_PROFILE_DECODE": "1"}):
            self.assertEqual(resolve_settings(wanted, "dynamic"), wanted)
            self.assertEqual(resolve_settings(None, "dynamic"), {})
        self.assertEqual(wanted["expert_page_size"], 64)

    def test_invalid_combinations_and_delegate(self):
        with self.assertRaises(ValueError):
            validate_settings("full", "paged", 16, "node", 256, False)
        for page, chunk in ((0, 256), (257, 256), (16, 0), (16, 1025)):
            with self.assertRaises(ValueError):
                validate_settings("dynamic", "resident", page, "node", chunk, False)
        paged = validate_settings("auto", "paged", 16, "node", 256, False)
        with self.assertRaises(RuntimeError):
            resolve_settings(paged, "full")
        self.assertEqual(resolve_settings(paged, "full", forced=True)["cache_mode"], "resident")
        self.assertEqual(paged["cache_mode"], "paged")

    def test_mtp_override_does_not_mutate_caller_arguments(self):
        kw = {"mtp": "auto", "max_length": 128}
        self.assertEqual(override_mtp((), kw, "off"), ((), {"mtp": "off", "max_length": 128}))
        self.assertEqual(kw["mtp"], "auto")
        self.assertEqual(override_mtp((), kw, "node"), ((), kw))
        args = (True, 128, 1., 50, .95, 0., 1., 42, 0., "auto", None)
        a, k = override_mtp(args, {}, "2")
        self.assertEqual(a[9:], ("2", None))
        self.assertEqual(k, {})

    def test_loader_passes_isolated_options_and_rejects_unknown_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "LLM").mkdir()
            (root / "LLM" / "test.safetensors").touch()
            regular = root / "regular.safetensors"
            regular.touch()
            fp = types.ModuleType("folder_paths")
            fp.models_dir = tmp
            fp.get_filename_list = lambda category: ["regular.safetensors", "other.pt"]
            fp.get_full_path_or_raise = lambda category, name: str(regular)
            fp.get_folder_paths = lambda category: [str(root / "embeddings")]
            self.assertEqual(model_names(fp), ["regular.safetensors", "[LLM] test.safetensors"])
            self.assertEqual(checkpoint_path(fp, "[LLM] test.safetensors"), str(root / "LLM" / "test.safetensors"))
            with self.assertRaises(ValueError):
                checkpoint_path(fp, "[LLM] ../regular.safetensors")
            from shared_clip_cache import shared_clip_cache
            class FakeClip:
                def __init__(self, weights=None):
                    self.weights = object() if weights is None else weights
                def clone(self):
                    return FakeClip(self.weights)
            shared_clip_cache.clear()
            self.addCleanup(shared_clip_cache.clear)
            node = Qwen4CLIPLoader()
            with patch.dict(sys.modules, {"folder_paths": fp}), patch("qwen4.loader.maybe_load") as load:
                sentinel = FakeClip()
                load.return_value = sentinel
                self.assertEqual(node.load_clip("regular.safetensors", "full", "resident", 16,
                                                "off", 256, False), (sentinel,))
                settings = load.call_args.args[0]["model_options"]["qwen4_settings"]
                self.assertEqual(settings["vram_mode"], "full")
                second, = node.load_clip("regular.safetensors", "full", "preallocated", 16, "2", 512, True)
                self.assertEqual(load.call_count, 1)
                self.assertIs(second.weights, sentinel.weights)
                self.assertIsNot(second, sentinel)
                self.assertFalse(sentinel._qwen4_execution_options["profile_decode"])
                self.assertTrue(second._qwen4_execution_options["profile_decode"])
                self.assertEqual(second._qwen4_execution_options["mtp_override"], "2")
                tuned,=node.load_clip("regular.safetensors","full","preallocated",16,"off",512,False,
                                     prefill_gemm="tuned",prefill_row_cache="bypass",prefill_pipeline=True)
                self.assertEqual(load.call_count,1)
                self.assertIs(tuned.weights,sentinel.weights)
                self.assertEqual(tuned._qwen4_execution_options["prefill_gemm"],"tuned")
                self.assertEqual(tuned._qwen4_execution_options["prefill_row_cache"],"bypass")
                self.assertTrue(tuned._qwen4_execution_options["prefill_pipeline"])
                load.return_value = FakeClip()
                third, = node.load_clip("regular.safetensors", "dynamic", "resident", 64, "2", 512, True)
                self.assertEqual(load.call_count, 2)
                self.assertIsNot(third.weights, sentinel.weights)
                self.assertEqual(settings["vram_mode"], "full")
                new = load.call_args.args[0]["model_options"]["qwen4_settings"]
                self.assertEqual(new["expert_page_size"], 64)
                self.assertEqual(new["mtp_override"], "node")
                self.assertEqual(third._qwen4_execution_options["mtp_override"], "2")
                load.return_value = None
                with self.assertRaises(ValueError):
                    node.load_clip("regular.safetensors", "full", "resident", 16, "off", 256, False)


    def test_runtime_settings_scoped_and_restored_on_error(self):
        from qwen4.loader_settings import scoped_execution_options, split_execution_settings
        wanted = validate_settings("dynamic", "paged", 256, "off", 512, True)
        structural, execution = split_execution_settings(wanted)
        self.assertFalse(structural["profile_decode"])
        runtime = types.SimpleNamespace(**structural)
        with self.assertRaisesRegex(RuntimeError, "test exception"):
            with scoped_execution_options(runtime, execution, dynamic=True):
                self.assertTrue(runtime.profile_decode)
                self.assertEqual(runtime.cache_mode, "paged")
                self.assertEqual(runtime.prefill_chunk_size, 512)
                raise RuntimeError("test exception")
        self.assertEqual(vars(runtime), structural)
        with scoped_execution_options(runtime, execution, dynamic=False):
            self.assertEqual(runtime.cache_mode, "resident")
        self.assertEqual(vars(runtime), structural)
