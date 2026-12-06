"""CPU reference runtime unit checks, independent of ComfyUI installation."""
import unittest
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch not installed")
class RuntimeTests(unittest.TestCase):
    def test_route_map(self):
        from qwen4.runtime import routing_map, ordered_shard_names
        self.assertEqual(routing_map([{"expert_indices": [0, 2]}, {"expert_indices": [1]}], 3),
                         [(0, 0), (1, 0), (0, 1)])
        with self.assertRaises(ValueError):
            routing_map([{"expert_indices": [0, 0]}], 2)
        self.assertEqual(ordered_shard_names(["x.shard_1.weight", "x.shard_0.weight"], "x"),
                         ["x.shard_0.weight", "x.shard_1.weight"])
        with self.assertRaises(ValueError):
            ordered_shard_names(["x.shard_2.weight"], "x")

    def test_cpu_embedding_not_registered(self):
        from qwen4.runtime import CPUEmbedding
        from qwen4.memory import CPUEmbeddingTable
        table = CPUEmbeddingTable(torch.tensor([[1., 2.], [3., 4.]]))
        m = CPUEmbedding(table, torch.float32)
        self.assertFalse(list(m.parameters()))
        self.assertFalse(list(m.buffers()))
        torch.testing.assert_close(m(torch.tensor([1])), torch.tensor([[3., 4.]]))

    def test_empty_optional_media_do_not_reject_text_generation(self):
        from qwen4.runtime import nonempty_media_inputs
        self.assertEqual(nonempty_media_inputs({
            "image": None, "images": [], "video": None, "videos": {},
            "audio": None, "audios": (),
        }), [])
        self.assertEqual(nonempty_media_inputs({"image": torch.empty(0)}), [])
        self.assertEqual(nonempty_media_inputs({
            "images": {"image1": None, "image2": None},
            "videos": {"video1": []},
            "audios": {"audio1": {"waveform": None}},
        }), [])

    def test_real_media_is_identified_without_silently_dropping_it(self):
        from qwen4.runtime import nonempty_media_inputs
        active = nonempty_media_inputs({
            "image": torch.zeros((1, 64, 64, 3)),
            "images": [],
            "videos": {"video1": torch.zeros((1, 1, 8, 8, 3))},
            "audio": {"waveform": torch.zeros((1, 1024))},
        })
        self.assertEqual(active, ["image", "videos", "audio"])
        self.assertEqual(nonempty_media_inputs({"videos": "connected"}), ["videos"])

    def test_sampling_and_token_contract(self):
        from qwen4.runtime import token_ids, sample_token
        self.assertEqual(token_ids({"qwen4": [[(1, 1.), (2, 1.)]]}), [1, 2])
        gen = torch.Generator().manual_seed(1)
        scores = torch.tensor([0., 2., 1.])
        self.assertEqual(sample_token(scores, [], gen, False, 1., 0, 1., 0., 1., 0.), 1)
        self.assertEqual(sample_token(scores, [], gen, True, 1., 1, 1., 0., 1., 0.), 1)


    def test_routed_experts_matches_dense_reference(self):
        from qwen4.runtime import PackedBank, RoutedExperts
        from torch import nn
        from torch.nn import functional as F
        class DenseBank(nn.Module):
            def __init__(self, weights):
                super().__init__()
                self.register_buffer("weights", weights)
            def expert_linear(self, x, i):
                return F.linear(x, self.weights[i])
        torch.manual_seed(1)
        gate = torch.randn(3, 8, 4)
        down = torch.randn(3, 4, 4)
        # Different fallback group assignments for the two projections.
        g = PackedBank([DenseBank(gate[[0, 2]]), DenseBank(gate[[1]])], [(0, 0), (1, 0), (0, 1)])
        d = PackedBank([DenseBank(down[[1, 2]]), DenseBank(down[[0]])], [(1, 0), (0, 0), (0, 1)])
        routed = RoutedExperts(g, d, F.silu, 3)
        x = torch.randn(4, 4)
        ids = torch.tensor([[0, 1], [2, 0], [1, 2], [0, 2]])
        scores = torch.rand(4, 2)
        expected = torch.zeros_like(x)
        for token in range(4):
            for j in range(2):
                e = ids[token, j]
                a, b = F.linear(x[token], gate[e]).chunk(2)
                expected[token] += F.linear(F.silu(a) * b, down[e]) * scores[token, j]
        torch.testing.assert_close(routed(x, ids, scores), expected)
        # Single-token decode follows the same routing math as the batch path.
        for i in range(len(x)):
            torch.testing.assert_close(routed(x[i:i+1], ids[i:i+1], scores[i:i+1]),
                                       expected[i:i+1])
        # Duplicate routed assignments retain the original accumulation order.
        repeated = torch.tensor([[2, 0, 2]])
        scores2 = torch.tensor([[.2, .3, .5]])
        expected2 = torch.zeros_like(x[:1])
        for slot in (1, 0, 2):
            e = int(repeated[0, slot])
            a, b = F.linear(x[:1], gate[e]).chunk(2, dim=-1)
            expected2 += F.linear(F.silu(a) * b, down[e]) * scores2[0, slot]
        torch.testing.assert_close(routed(x[:1], repeated, scores2), expected2)


    def test_reference_model_meta_loading_and_cache(self):
        import os
        from qwen4.runtime import reference_classes, WeightReader
        from torch import nn
        from torch.nn import functional as F
        from types import SimpleNamespace
        try:
            refs = reference_classes()
        except RuntimeError:
            if os.environ.get("QWEN4_REQUIRE_REFERENCE") == "1":
                raise
            self.skipTest("Official Qwen4 reference package unavailable")
        cfg = refs.config(
            vocab_size=64, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_key_head_dim=16, linear_value_head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2,
            moe_intermediate_size=16, shared_expert_intermediate_size=16,
            num_experts=4, num_experts_per_tok=2, hc_count=2, hc_lowrank=8,
            layer_types=["linear_attention", "indexed_attention"],
            ple_layer_ids=[1], ple_embed_dim=16, heads_per_ngram=2,
            ngram_size=3, ngram_vocab_size_base=17, make_ngram_vocab_size_divisible_by=8,
            split_ngram_parts=2, indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
            max_position_embeddings=128, eos_token_id=2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                             "partial_rotary_factor": 1., "mrope_section": [3, 3, 2]})
        cfg._attn_implementation = "eager"
        torch.manual_seed(5)
        dense = refs.model(cfg).eval()
        weights = {}
        prefix = "model.language_model"
        for name, tensor in dense.state_dict().items():
            key = prefix + "." + name
            if name.endswith("ngram_embedding.weight"):
                base = key[:-7]
                for i, shard in enumerate(tensor.chunk(2)):
                    weights[f"{base}.shard_{i}.weight"] = shard.contiguous()
            else:
                weights[key] = tensor
        class Reader:
            def keys(self):
                return weights.keys()
            def get_tensor(self, name):
                return weights[name]
        class DenseBank(nn.Module):
            def __init__(self, e, k, n, bias=False, device="cpu"):
                super().__init__()
                self.weight = nn.Parameter(torch.empty(e, n, k, device=device))
            def expert_linear(self, x, i):
                return F.linear(x, self.weight[i])
        with torch.device("meta"):
            model = refs.model(cfg)
        reader = WeightReader(Reader(), {"expert_banks": {}, "quantized": {}},
                              SimpleNamespace(Linear=nn.Linear, MoEExperts=DenseBank), torch.float32,
                              bank_chunk=2)
        reader.populate(model, prefix, refs)
        self.assertEqual(set(weights), reader.used)
        self.assertFalse(any(x.is_meta for x in model.parameters()))
        model.eval()
        # Test both prefix and recurrent one-token decode, not just model construction.
        with torch.no_grad():
            a, b = refs.cache(config=cfg), refs.cache(config=cfg)
            for ids in (torch.tensor([[3, 4, 5, 6, 7]]), torch.tensor([[8]])):
                ra = dense(input_ids=ids, cache=a, use_cache=True)
                rb = model(input_ids=ids, cache=b, use_cache=True)
                a, b = ra.cache, rb.cache
                torch.testing.assert_close(ra.last_hidden_state, rb.last_hidden_state, rtol=1e-4, atol=1e-5)

            # Reject the second token of a speculative pair across a QSA
            # compression boundary. Verify the next output against the
            # non-speculative recurrent/PLE/QSA cache.
            a, b = refs.cache(config=cfg), refs.cache(config=cfg)
            prefix_ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]])
            a = model(input_ids=prefix_ids, cache=a, use_cache=True).cache
            b = model(input_ids=prefix_ids, cache=b, use_cache=True).cache
            a = model(input_ids=torch.tensor([[10]]), cache=a, use_cache=True).cache
            b.activate_past_recording(recurrent_states_to_keep=1)
            b = model(input_ids=torch.tensor([[10, 11]]), cache=b, use_cache=True).cache
            b.crop(-1)
            self.assertEqual(int(a.get_seq_length()), int(b.get_seq_length()))
            ra = model(input_ids=torch.tensor([[12]]), cache=a, use_cache=True)
            rb = model(input_ids=torch.tensor([[12]]), cache=b, use_cache=True)
            torch.testing.assert_close(ra.last_hidden_state, rb.last_hidden_state, rtol=1e-4, atol=1e-5)

            # The writable-cache bridge retains the same reference QSA, PLE,
            # and recurrent math. Exercise its real lease/append/crop logic
            # with CPU storage, independent of native CUDA VBAR availability.
            from contextlib import contextmanager
            from qwen4.paged_cache import PagedCacheSession, cache_layout
            layout = cache_layout(cfg, 32, torch.float32)
            class CPUBacking:
                def __init__(self):
                    self.storage = [{name: torch.zeros(shape, dtype=dtype)
                                     for name, (shape, dtype) in fields.items()}
                                    for fields in layout]
                @contextmanager
                def lease(self, idx):
                    yield self.storage[idx]
            ordinary = refs.cache(config=cfg)
            paged = refs.cache(config=cfg)
            with PagedCacheSession(paged, model.layers, CPUBacking(), layout):
                for tokens in ([[3, 4, 5, 6, 7]], [[8, 9]], [[10]]):
                    ids = torch.tensor(tokens)
                    ra = model(input_ids=ids, cache=ordinary, use_cache=True)
                    rb = model(input_ids=ids, cache=paged, use_cache=True)
                    torch.testing.assert_close(ra.last_hidden_state, rb.last_hidden_state,
                                               rtol=1e-4, atol=1e-5)
                    self.assertEqual(int(ordinary.get_seq_length()), int(paged.get_seq_length()))
                    self.assertTrue(paged.layers[0].recurrent_states[0].is_meta)
                    self.assertTrue(paged.layers[1].keys.is_meta)
                # Reject the second verification token, then continue.
                for cache in (ordinary, paged):
                    cache.activate_past_recording(recurrent_states_to_keep=1)
                    model(input_ids=torch.tensor([[11, 12]]), cache=cache, use_cache=True)
                    cache.crop(-1)
                ra = model(input_ids=torch.tensor([[13]]), cache=ordinary, use_cache=True)
                rb = model(input_ids=torch.tensor([[13]]), cache=paged, use_cache=True)
                torch.testing.assert_close(ra.last_hidden_state, rb.last_hidden_state,
                                           rtol=1e-4, atol=1e-5)
                self.assertEqual(int(ordinary.get_seq_length()), int(paged.get_seq_length()))
            self.assertNotIn("crop", vars(paged))
            self.assertNotIn("update", vars(paged.layers[1]))
            self.assertFalse(any(layer._forward_pre_hooks for layer in model.layers))

            from qwen4.resident_cache import preallocated_cache
            ordinary = refs.cache(config=cfg)
            reserved = refs.cache(config=cfg)
            with preallocated_cache(reserved,cfg,32):
                for tokens in ([[3,4,5,6,7]], [[8]], [[9,10]]):
                    ids = torch.tensor(tokens)
                    ra=model(input_ids=ids,cache=ordinary,use_cache=True)
                    rb=model(input_ids=ids,cache=reserved,use_cache=True)
                    torch.testing.assert_close(ra.last_hidden_state,rb.last_hidden_state,rtol=1e-4,atol=1e-5)
                original_pointer=reserved.layers[1].keys.untyped_storage().data_ptr()
                for cache in (ordinary,reserved):
                    cache.activate_past_recording(recurrent_states_to_keep=1)
                    model(input_ids=torch.tensor([[11,12]]),cache=cache,use_cache=True)
                    cache.crop(-1)
                ra=model(input_ids=torch.tensor([[13]]),cache=ordinary,use_cache=True)
                rb=model(input_ids=torch.tensor([[13]]),cache=reserved,use_cache=True)
                torch.testing.assert_close(ra.last_hidden_state,rb.last_hidden_state,rtol=1e-4,atol=1e-5)
                self.assertEqual(original_pointer,reserved.layers[1].keys.untyped_storage().data_ptr())
                self.assertEqual(int(ordinary.get_seq_length()),int(reserved.get_seq_length()))
            self.assertNotIn("update",vars(reserved.layers[1]))

            # Host PLE preparation must match ordinary reference cache state
            # across short initial chunks, EOS resets and multimodal-style
            # inputs_embeds + original PLE token IDs.
            from qwen4.host_ple import HostPLE
            host = HostPLE(model)
            ordinary = refs.cache(config=cfg)
            prepared = refs.cache(config=cfg)
            past = []
            for tokens in ([3], [4,2,7,8], [9], [2], [10,11,12]):
                ids = torch.tensor([tokens])
                ra = dense(input_ids=ids,cache=ordinary,use_cache=True)
                with host.prepare(tokens,past,prepared,torch.device("cpu")) as stats:
                    self.assertGreater(stats["bytes"],0)
                    rb = model(inputs_embeds=model.embed_tokens(ids),
                               ple_input_ids=ids,cache=prepared,use_cache=True)
                torch.testing.assert_close(ra.last_hidden_state,rb.last_hidden_state,
                                           rtol=1e-4,atol=1e-5)
                self.assertEqual(stats["layers_used"],len(host.entries))
                for m,_,_ in host.entries:
                    torch.testing.assert_close(ordinary.get_conv_state(m.layer_idx,state_idx=2),
                                               prepared.get_conv_state(m.layer_idx,state_idx=2))
                self.assertTrue(all(getattr(m,"_qwen4_prepared",None) is None
                                    for m,_,_ in host.entries))
                past.extend(tokens)
            # Lookahead must use the same host history and not advance the
            # reference cache in the worker. Exercise EOS and a short tail.
            from qwen4.host_ple import PrefillPipeline
            from qwen4.memory import prefill_row_cache_mode
            prompt=[3,4,2,7,8,9,2,10,11,12]
            ordinary2=refs.cache(config=cfg)
            prepared2=refs.cache(config=cfg)
            with prefill_row_cache_mode("bypass"), PrefillPipeline(host,prompt,3,True) as pipeline:
                for start in range(0,len(prompt),3):
                    chunk=prompt[start:start+3]
                    prev=prompt[max(0,start-host.context_len):start]
                    ids=torch.tensor([chunk])
                    item=pipeline.take(start)
                    ra=dense(input_ids=ids,cache=ordinary2,use_cache=True)
                    with host.prepare(chunk,prev,prepared2,torch.device("cpu"),prepared=item) as stats:
                        rb=model(inputs_embeds=model.embed_tokens(ids),ple_input_ids=ids,
                                 cache=prepared2,use_cache=True)
                    torch.testing.assert_close(ra.last_hidden_state,rb.last_hidden_state,rtol=1e-4,atol=1e-5)
                    self.assertEqual(stats["cache_hits"],0)
                    self.assertEqual(stats["layers_used"],len(host.entries))
            # Calls outside a prepared scope retain the original reference path.
            ids = torch.tensor([[13,14]])
            ra = dense(input_ids=ids,cache=ordinary,use_cache=True)
            rb = model(input_ids=ids,cache=prepared,use_cache=True)
            torch.testing.assert_close(ra.last_hidden_state,rb.last_hidden_state,
                                       rtol=1e-4,atol=1e-5)

            # Adapt reference direct-access modules using a tiny mock of
            # Comfy's cast interface; resident CPU math must remain identical.
            import sys
            import types
            from unittest.mock import patch
            from qwen4.residency import adapt_text_direct_modules
            class CastWeightBiasOp:
                comfy_cast_weights = False
                weight_function = []
                bias_function = []
            ops = types.ModuleType("comfy.ops")
            ops.CastWeightBiasOp = CastWeightBiasOp
            comfy = types.ModuleType("comfy")
            comfy.ops = ops
            with patch.dict(sys.modules, {"comfy": comfy, "comfy.ops": ops}):
                adapt_text_direct_modules(model)
                ids = torch.tensor([[3, 4, 5, 6, 7]])
                a = dense(input_ids=ids, cache=refs.cache(config=cfg), use_cache=True)
                b = model(input_ids=ids, cache=refs.cache(config=cfg), use_cache=True)
                torch.testing.assert_close(a.last_hidden_state, b.last_hidden_state,
                                           rtol=1e-4, atol=1e-5)

