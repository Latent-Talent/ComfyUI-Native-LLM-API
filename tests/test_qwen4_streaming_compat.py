"""Qwen4 per-token reporting works on old and current ComfyUI versions."""
from types import SimpleNamespace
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


if __name__ == "__main__":
    unittest.main()
