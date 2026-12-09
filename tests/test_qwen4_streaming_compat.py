"""Qwen4 per-token reporting works on old and current ComfyUI versions."""
from types import SimpleNamespace, ModuleType
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

from qwen4.streaming_compat import get_token_reporter


class TokenStreamingCompatibilityTests(unittest.TestCase):
    def tearDown(self):
        get_token_reporter.cache_clear()

    def test_modern_comfyui_reporter_is_preferred(self):
        observed = []
        modern = SimpleNamespace(report_generated_tokens=lambda ids: observed.append(list(ids)))
        get_token_reporter.cache_clear()
        with patch("qwen4.streaming_compat.importlib.import_module", return_value=modern) as imported:
            callback = get_token_reporter()
            callback([1, 2])
        self.assertEqual(observed, [[1, 2]])
        imported.assert_called_once_with("comfy.text_encoders.token_stream")

    def test_legacy_llama_export_is_supported(self):
        observed = []
        def import_module(name):
            if name == "comfy.text_encoders.token_stream":
                raise ModuleNotFoundError("No module named 'comfy.text_encoders.token_stream'", name=name)
            return SimpleNamespace(report_generated_tokens=lambda ids: observed.append(list(ids)))
        get_token_reporter.cache_clear()
        with patch("qwen4.streaming_compat.importlib.import_module", side_effect=import_module):
            callback = get_token_reporter()
            callback([7])
        self.assertEqual(observed, [[7]])

    def test_missing_optional_stream_modules_do_not_crash_text_generation(self):
        def import_module(name):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        get_token_reporter.cache_clear()
        with patch("qwen4.streaming_compat.importlib.import_module", side_effect=import_module):
            with self.assertLogs("native_llm_api.qwen4", level="WARNING") as log:
                callback = get_token_reporter()
        self.assertIsNone(callback([1, 2, 3]))
        self.assertIn("incremental text preview is disabled", " ".join(log.output))

    def test_missing_non_stream_dependency_still_raises(self):
        def import_module(_name):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        get_token_reporter.cache_clear()
        with patch("qwen4.streaming_compat.importlib.import_module", side_effect=import_module):
            with self.assertRaisesRegex(ModuleNotFoundError, "torch"):
                get_token_reporter()

    def test_module_without_optional_callback_is_ignored(self):
        get_token_reporter.cache_clear()
        with patch("qwen4.streaming_compat.importlib.import_module", return_value=SimpleNamespace()):
            with self.assertLogs("native_llm_api.qwen4", level="WARNING"):
                self.assertIsNone(get_token_reporter()([42]))


class DirectAPIStreamingTests(unittest.TestCase):
    def setUp(self):
        # Load the same package layout ComfyUI uses, without importing GPU code.
        root = Path(__file__).resolve().parents[1]
        package = "_qwen4_streaming_bridge_test"
        parent = ModuleType(package)
        parent.__path__ = [str(root)]
        qwen = ModuleType(package + ".qwen4")
        qwen.__path__ = [str(root / "qwen4")]
        self.modules = patch.dict(sys.modules, {package: parent, qwen.__name__: qwen})
        self.modules.start()
        self.addCleanup(self.modules.stop)

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module

        self.stream = load(package + ".streaming", root / "streaming.py")
        self.bridge = load(package + ".qwen4.streaming_compat",
                           root / "qwen4" / "streaming_compat.py")
        self.clip = SimpleNamespace(decode=lambda ids: "".join(chr(64 + i) for i in ids))
        self.session = self.stream.register("request")
        self.addCleanup(self.stream.release, "request")

    def test_accepted_tokens_arrive_before_completion_with_native_previews(self):
        observed = []
        native = lambda ids: observed.append(list(ids))
        with patch.object(self.bridge, "get_token_reporter", return_value=native), \
                patch.object(self.stream, "install_progress_tap"):
            self.assertIs(self.bridge.get_generation_reporter(), native)
            with self.stream.native_capture("request", self.clip):
                report = self.bridge.get_generation_reporter()
                report([1])
                self.assertEqual(self.session.snapshot()["content"], "A")
                self.assertFalse(self.session.snapshot()["generation_completed"])
                report([1, 2, 3, 4])
                self.assertEqual(self.session.snapshot()["content"], "ABCD")
                self.assertEqual(self.session.snapshot()["completion_tokens"], 4)
            self.assertIs(self.bridge.get_generation_reporter(), native)
            self.bridge.get_generation_reporter()([9])
        self.assertEqual(observed, [[1], [1, 2, 3, 4], [9]])
        self.assertEqual(self.session.snapshot()["content"], "ABCD")

    def test_old_comfyui_still_streams_and_cancellation_propagates(self):
        def missing(name):
            raise ModuleNotFoundError(name, name=name)
        with patch.object(self.bridge.importlib, "import_module", side_effect=missing), \
                patch.object(self.stream, "install_progress_tap"):
            with self.stream.native_capture("request", self.clip):
                with self.assertLogs("native_llm_api.qwen4", level="WARNING"):
                    report = self.bridge.get_generation_reporter()
                report([1])
                self.assertEqual(self.session.snapshot()["content"], "A")
                self.session.cancelled = True
                with self.assertRaises(self.stream.GenerationCancelled):
                    report([1, 2])

    def test_stop_sequence_propagates_and_capture_is_restored(self):
        self.session.stops = ("BC",)
        with patch.object(self.bridge, "get_token_reporter",
                          return_value=self.bridge._no_progress_callback), \
                patch.object(self.stream, "install_progress_tap"):
            with self.assertRaises(self.stream.StopAtSequence):
                with self.stream.native_capture("request", self.clip):
                    self.bridge.get_generation_reporter()([1, 2, 3])
            self.assertEqual(self.session.snapshot()["content"], "A")
            self.assertEqual(self.session.snapshot()["finish_reason"], "stop")
            self.assertIsNone(self.stream.current_token_sink())


if __name__ == "__main__":
    unittest.main()
