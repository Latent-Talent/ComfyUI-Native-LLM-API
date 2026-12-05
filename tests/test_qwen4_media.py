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
