"""Static QSA cache promotion parity across compression boundaries."""
import os
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class StaticQSATests(unittest.TestCase):
    def test_promotion_preserves_dynamic_decode_and_cache(self):
        from qwen4.runtime import reference_classes
        from qwen4.resident_cache import preallocated_cache
        from qwen4.static_qsa import promote_qsa_cache,static_qsa_tensors
        try:
            refs=reference_classes()
        except RuntimeError:
            if os.environ.get("QWEN4_REQUIRE_REFERENCE")=="1":
                raise
            self.skipTest("Pinned reference unavailable")
        cfg=refs.config(vocab_size=64,hidden_size=32,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            linear_key_head_dim=16,linear_value_head_dim=16,
            linear_num_key_heads=2,linear_num_value_heads=2,
            moe_intermediate_size=16,shared_expert_intermediate_size=16,
            num_experts=4,num_experts_per_tok=2,hc_count=2,hc_lowrank=8,
            layer_types=["linear_attention","indexed_attention"],ple_layer_ids=[],
            indexer_n_heads=2,indexer_kv_heads=1,indexer_head_dim=16,
            indexer_budget=8,indexer_compress_ratio=4,max_position_embeddings=128,
            eos_token_id=2,rope_parameters={"rope_type":"default","rope_theta":10000.,
                         "partial_rotary_factor":1.,"mrope_section":[3,3,2]})
        cfg._attn_implementation="sdpa"
        torch.manual_seed(91)
        model=refs.model(cfg).eval()
        a,b=refs.cache(config=cfg),refs.cache(config=cfg)
        with torch.no_grad(),preallocated_cache(b,cfg,32):
            for ids in (torch.tensor([[3,4,5]]),torch.tensor([[6,7,8,9]])):
                ra=model(input_ids=ids,cache=a,use_cache=True)
                rb=model(input_ids=ids,cache=b,use_cache=True)
                torch.testing.assert_close(ra.last_hidden_state,rb.last_hidden_state)
            backing=b.layers[1]._qwen4_resident_kv
            self.assertEqual(promote_qsa_cache(b,cfg,32),1)
            layer=b.layers[1]
            self.assertIs(layer.keys,backing[0])
            self.assertIs(layer.values,backing[1])
            identities=[x.data_ptr() for x in static_qsa_tensors(layer)]
            for i in range(12):
                ids=torch.tensor([[10+i]])
                position=torch.full((3,1,1),7+i,dtype=torch.long)
                ra=model(input_ids=ids,cache=a,position_ids=position,use_cache=True)
                rb=model(input_ids=ids,cache=b,position_ids=position,use_cache=True)
                torch.testing.assert_close(ra.last_hidden_state,rb.last_hidden_state,rtol=1e-4,atol=1e-5)
                n=8+i
                self.assertEqual(int(layer.get_seq_length()),n)
                torch.testing.assert_close(layer.keys[...,:n,:],a.layers[1].keys,rtol=1e-4,atol=1e-5)
                torch.testing.assert_close(layer.values[...,:n,:],a.layers[1].values,rtol=1e-4,atol=1e-5)
                torch.testing.assert_close(layer.compression_tails["indexer"],a.layers[1].compression_tails["indexer"],rtol=1e-4,atol=1e-5)
                complete=n//4
                torch.testing.assert_close(layer.compressed_states["indexer"][:,:complete],
                                            a.layers[1].compressed_states["indexer"][:,:complete],rtol=1e-4,atol=1e-5)
                self.assertEqual([x.data_ptr() for x in static_qsa_tensors(layer)],identities)
