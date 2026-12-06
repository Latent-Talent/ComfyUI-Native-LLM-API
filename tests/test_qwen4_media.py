import unittest
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch not installed")
class MediaTests(unittest.TestCase):
    def test_comfy_media_batches(self):
        from qwen4.media import collect_media
        image = torch.ones(2, 4, 5, 3)
        video = torch.zeros(6, 4, 5, 3)
        images, videos = collect_media({"images": {"image1": image, "image2": None},
                                        "videos": [video]})
        self.assertEqual(len(images), 2)
        self.assertEqual(len(videos), 1)
        self.assertEqual(tuple(videos[0].shape), (6, 4, 5, 3))
        self.assertEqual(images[0].dtype, torch.uint8)
        self.assertEqual(int(images[0].max()), 255)

    def test_embedding_replacement_preserves_text(self):
        from qwen4.media import replace_embeddings
        ids = torch.tensor([[1, 9, 9, 2]])
        embeds = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
        features = torch.full((2, 3), -1.)
        out = replace_embeddings(embeds, ids, 9, features)
        torch.testing.assert_close(out[0, 1:3], features)
        torch.testing.assert_close(out[0, [0, 3]], embeds[0, [0, 3]])
        with self.assertRaises(ValueError):
            replace_embeddings(embeds, ids, 9, features[:1])

    def test_empty_and_bad_inputs(self):
        from qwen4.media import collect_media
        self.assertEqual(collect_media({"image": None, "videos": []}), ([], []))
        with self.assertRaises(ValueError):
            collect_media({"images": [torch.zeros(3, 4, 5, 2)]})


    def test_thinking_modes_for_text_and_media(self):
        from unittest.mock import Mock
        from qwen4.runtime import Qwen4Tokenizer
        from qwen4.media import prepare_media

        def render(messages, **kwargs):
            # Qwen4's official compatibility template requires 'off',
            # not the API-level alias 'none', when thinking is disabled.
            enabled = kwargs["enable_thinking"]
            self.assertEqual(kwargs["reasoning_effort"],
                             "high" if enabled else "off")
            return "rendered"

        tokenizer = Qwen4Tokenizer.__new__(Qwen4Tokenizer)
        tokenizer.backend = Mock()
        tokenizer.backend.apply_chat_template.side_effect = render
        tokenizer.backend.encode.return_value = [1, 2]
        processor = Mock()
        processor.image_token_id = 9
        processor.video_token_id = 10
        processor.apply_chat_template.side_effect = render
        processor.return_value = {
            "input_ids": torch.tensor([[1, 9, 2]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 0]])}
        config = {"image_token_id": 9, "video_token_id": 10}

        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                tokens = tokenizer.tokenize_with_weights("hello", thinking=thinking)
                self.assertEqual(tokens["qwen4"], [[(1, 1.0), (2, 1.0)]])
                tokens = prepare_media(processor, config, "describe",
                    {"image": torch.ones(1, 4, 5, 3), "thinking": thinking})
                self.assertEqual(tokens["qwen4"], [[(1, 1.0), (9, 1.0), (2, 1.0)]])
        self.assertEqual(tokenizer.backend.apply_chat_template.call_count, 2)
        self.assertEqual(processor.apply_chat_template.call_count, 2)


    def test_dynamic_vision_joint_admission_reuses_patcher_and_clears_activity(self):
        from unittest.mock import Mock, patch
        from qwen4.media import VisionSource
        source=VisionSource.__new__(VisionSource)
        source.dtype=torch.bfloat16
        source._vision_patcher=None
        source._vision_key=None
        source._build=Mock(return_value=object())
        text=Mock()
        text.is_dynamic.return_value=True
        text.load_device=torch.device("cuda:0")
        text.offload_device=torch.device("cpu")
        text.loaded_size.return_value=15*(1<<30)
        vision=Mock()
        vision.loaded_size.return_value=843*(1<<20)
        with patch("qwen4.residency.prepare_auxiliary",return_value=vision) as prepare, \
             patch("qwen4.residency.load_managed") as load, \
             patch("qwen4.residency.release_auxiliary") as release:
            with source._managed_vision(text,4*(1<<30)) as active:
                self.assertIs(active,vision.model)
            with self.assertRaisesRegex(RuntimeError,"cancel"):
                with source._managed_vision(text,4*(1<<30)) as active:
                    self.assertIs(active,vision.model)
                    raise RuntimeError("cancel")
            self.assertEqual(prepare.call_count,1)
            self.assertEqual(source._build.call_count,1)
            self.assertEqual(load.call_count,2)
            load.assert_called_with([text,vision],4*(1<<30))
            self.assertEqual(vision.set_in_use_by_current_prompt.call_count,2)
            vision.set_in_use_by_current_prompt.assert_called_with(False)
            release.assert_not_called()
