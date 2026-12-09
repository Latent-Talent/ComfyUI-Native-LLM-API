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

    def test_mtp_media_positions_preserve_axes_and_decode_offset(self):
        from qwen4.media import MediaMTPPrefill
        pos=torch.tensor([[[0,1,1,2,3]],[[0,1,2,2,3]],[[0,1,1,2,3]]])
        embeds=torch.arange(15,dtype=torch.float32).reshape(1,5,3)
        prompt=MediaMTPPrefill(embeds,pos,torch.tensor([[-1]]),5)
        device=torch.device("cpu")
        torch.testing.assert_close(prompt.embedding_slice(1,3,device),embeds[:,1:4])
        torch.testing.assert_close(prompt.positions(1,2,device),pos[:,:,1:3])
        torch.testing.assert_close(prompt.positions(4,2,device),
                                   torch.cat((pos[:,:,4:],torch.full((3,1,1),4)),dim=-1))
        torch.testing.assert_close(prompt.positions(5,2,device),
                                   torch.tensor([4,5]).view(1,1,2).expand(3,1,2))
        # Target rejection rolls back a physical token, not a rotary position.
        torch.testing.assert_close(prompt.positions(6,2,device),
                                   torch.tensor([5,6]).view(1,1,2).expand(3,1,2))
        with self.assertRaises(ValueError):
            MediaMTPPrefill(embeds,pos[:,:,:-1],torch.tensor([[-1]]),5)
        with self.assertRaises(ValueError):
            prompt.embedding_slice(4,2,device)

    def test_mtp_shifted_vision_prefill_across_chunks(self):
        from qwen4.media import MediaMTPPrefill,shifted_media_draft_chunk
        wide=torch.arange(24,dtype=torch.float32).reshape(1,6,4)
        embeds=torch.arange(12,dtype=torch.float32).reshape(1,6,2)
        pos=torch.tensor([[[0,1,1,2,3,4]],[[0,1,2,2,3,4]],[[0,1,1,2,3,4]]])
        prompt=MediaMTPPrefill(embeds,pos,torch.tensor([[-1]]),6)
        for chunk_size in (1,2,4,6):
            cursor=0
            last=None
            all_wide,all_embeddings,all_positions=[],[],[]
            for start in range(0,6,chunk_size):
                chunk=wide[:,start:start+chunk_size]
                shifted,selected=shifted_media_draft_chunk(last,chunk,
                    prompt.embedding_slice(start,chunk.shape[1],"cpu"))
                if shifted.shape[1]:
                    all_wide.append(shifted)
                    all_embeddings.append(selected)
                    all_positions.append(prompt.positions(cursor,shifted.shape[1],"cpu"))
                    cursor+=shifted.shape[1]
                last=chunk[:,-1:]
            self.assertEqual(cursor,5)
            torch.testing.assert_close(torch.cat(all_wide,dim=1),wide[:,:-1])
            torch.testing.assert_close(torch.cat(all_embeddings,dim=1),embeds[:,1:])
            torch.testing.assert_close(torch.cat(all_positions,dim=-1),pos[:,:,:-1])
            # First proposed text token pairs with the last prompt residual.
            torch.testing.assert_close(prompt.positions(cursor,1,"cpu"),pos[:,:,-1:])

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


    def test_explicit_image_markers_are_not_duplicated(self):
        from unittest.mock import Mock
        from qwen4.media import prepare_media
        processor = Mock()
        processor.image_token_id = 9
        processor.video_token_id = 10
        marker = "<|vision_start|><|image_pad|><|vision_end|>"
        text = "Earlier context. Picture 1: " + marker + " Then picture 2: " + marker
        def render(messages, **kwargs):
            content = messages[-1]["content"]
            self.assertEqual(content, [{"type": "text", "text": text}])
            return "wrapped " + content[0]["text"]
        processor.apply_chat_template.side_effect = render
        processor.return_value = {
            "input_ids": torch.tensor([[1, 9, 2, 9, 3]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 0, 1, 0]]),
            "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
            "pixel_values": torch.ones(8, 3)}
        config = {"image_token_id": 9, "video_token_id": 10}
        image = torch.ones(1, 4, 5, 3)
        prepare_media(processor, config, text, {"images": [image, image]})
        self.assertEqual(processor.call_args.kwargs["text"][0].count("<|image_pad|>"), 2)
        self.assertEqual(len(processor.call_args.kwargs["images"]), 2)
        with self.assertRaisesRegex(ValueError, "do not match"):
            prepare_media(processor, config, text, {"images": [image]})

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
