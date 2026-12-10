import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable")
class H3Tests(unittest.TestCase):
    def test_target_tokenizer_namespace_and_regular_packages(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from qwen4.h3_pk import target_tokenizer_dirs
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing"
            package = root / "text_encoders"
            tok = package / "qwen25_tokenizer"
            tok.mkdir(parents=True)
            namespace = SimpleNamespace(__file__=None, __path__=[str(missing), str(package)])
            regular = SimpleNamespace(__file__=str(package / "__init__.py"), __path__=[str(package)])
            self.assertEqual(list(target_tokenizer_dirs(namespace)), [tok.resolve()])
            self.assertEqual(list(target_tokenizer_dirs(regular)), [tok.resolve()])
            self.assertEqual(list(target_tokenizer_dirs(SimpleNamespace(__file__=None))), [])

    def test_target_tokenizer_loads_namespace_package_offline(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import ModuleType, SimpleNamespace
        from unittest.mock import Mock, patch
        from qwen4.h3_pk import target_tokenizer
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qwen25_tokenizer").mkdir()
            package = ModuleType("comfy.text_encoders")
            package.__file__ = None
            package.__path__ = [str(root)]
            comfy = ModuleType("comfy")
            comfy.text_encoders = package
            loader = Mock()
            sentinel = object()
            loader.from_pretrained.return_value = sentinel
            transformers = SimpleNamespace(AutoTokenizer=loader)
            target_tokenizer.cache_clear()
            try:
                with patch.dict(sys.modules, {"comfy": comfy, "comfy.text_encoders": package,
                                              "transformers": transformers}):
                    self.assertIs(target_tokenizer(), sentinel)
                    loader.from_pretrained.assert_called_once_with(
                        str(root.resolve() / "qwen25_tokenizer"),
                        use_fast=True, local_files_only=True)
            finally:
                target_tokenizer.cache_clear()

    def test_forced_segmentation(self):
        from qwen4.h3_pk import forced_ids
        class Target:
            def __call__(self, text, **kw):
                return {"input_ids": [1, 2, 3]}
            def decode(self, ids):
                return {(1,): "ab", (2,): "\ufffd", (2,3): "你"}[tuple(ids)]
        class Donor:
            def encode(self, text, **kw):
                return {"ab":[7,8], "你":[9]}[text]
        self.assertEqual(forced_ids("ab你", Target(), Donor()), ([7,8,9], [1,2,2]))

    def test_capture_order_and_cleanup(self):
        from qwen4.h3_pk import capture_layers
        from torch import nn
        class Layer(nn.Module):
            def forward(self, x):
                return x + torch.tensor([1.,2.,3.,4.])
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Layer(), Layer()])
                self.hyper_connection_mixer = nn.Linear(4,2,bias=False)
            def forward(self,x):
                for layer in self.layers:
                    x=layer(x)
                return self.hyper_connection_mixer(x)
        model=Model()
        x=torch.tensor([[[5.,6.,5.,6.]]])
        out={}
        with capture_layers(model,(0,1,2),2,2,out):
            final=model(x)
        torch.testing.assert_close(out[0],torch.tensor([[[5.,6.]]]))
        torch.testing.assert_close(out[1],torch.tensor([[[7.,9.]]]))
        torch.testing.assert_close(out[2],final.detach())
        self.assertFalse(model.layers[0]._forward_hooks)
        self.assertFalse(model.layers[0]._forward_pre_hooks)

    def test_lora_applied_then_removed(self):
        from qwen4.h3_pk import lora_hooks
        from torch import nn
        m=nn.Sequential(nn.Linear(3,2,bias=False))
        a=torch.ones(1,3)
        b=torch.ones(2,1)
        x=torch.ones(1,3)
        base=m(x)
        with lora_hooks(m,{"0":(a,b)},.5):
            torch.testing.assert_close(m(x),base+1.5)
        torch.testing.assert_close(m(x),base)
        with self.assertRaisesRegex(ValueError,"missing"):
            with lora_hooks(m,{"absent":(a,b)},1):
                pass
        with self.assertRaisesRegex(RuntimeError,"bypassed"):
            with lora_hooks(m,{"0":(a,b)},1):
                pass
        self.assertFalse(m[0]._forward_hooks)

    def test_capture_preserves_dtype_and_packs_once(self):
        from qwen4.h3_pk import collect_chunk
        a=torch.tensor([[[1.,2.]]],dtype=torch.bfloat16)
        b=torch.tensor([[[3.,4.]]],dtype=torch.bfloat16)
        result=collect_chunk({5:b,0:a},(0,5))
        self.assertEqual(result.dtype,torch.float32)
        torch.testing.assert_close(result,torch.tensor([[[[1.,2.]]],[[[3.,4.]]]]))

    def test_lora_staging_matches_individual_factors(self):
        from qwen4.h3_pk import stage_lora_factors
        pairs={"a":(torch.randn(2,3),torch.randn(4,2)),
               "b":(torch.randn(1,4),torch.randn(5,1))}
        packed=stage_lora_factors(pairs,"cpu",torch.bfloat16)
        for name,(a,b) in pairs.items():
            torch.testing.assert_close(packed[name][0],a.bfloat16())
            torch.testing.assert_close(packed[name][1],b.bfloat16())

    def test_h3_bounded_delta_validation_and_generation_isolation(self):
        from collections import Counter
        from types import SimpleNamespace
        from qwen4.prefill_delta import chunk_with_validation
        q=torch.randn(1,128,2,4)
        g=torch.zeros(1,128,2)
        h=torch.zeros(1,2,4,4)
        stats=Counter()
        reference_sizes=[]
        def reference(q,k,v,**kw):
            reference_sizes.append(q.shape[1])
            return v.clone(),kw["initial_state"]+q.shape[1]
        def fast(q,k,v,**kw):
            return v.clone(),kw["initial_state"]+q.shape[1]
        first,second=SimpleNamespace(layer_idx=0),SimpleNamespace(layer_idx=1)
        geometries=set()
        for mod in (first,second):
            actual=chunk_with_validation(mod,fast,reference,q,q,q,g,g,h,stats,
                                         conditioning_geometries=geometries)
            torch.testing.assert_close(actual[0],q)
        self.assertEqual(reference_sizes,[128,64])
        self.assertEqual(stats["verified"],1)
        self.assertEqual(stats["sampled_verified"],1)
        self.assertFalse(hasattr(second,"_qwen4_fla_checked"))
        # The next ordinary LLM call must still perform its own full check.
        chunk_with_validation(second,fast,reference,q,q,q,g,g,h,stats)
        self.assertEqual(reference_sizes,[128,64,128])
        bad=SimpleNamespace(layer_idx=2)
        def incorrect(q,k,v,**kw):
            output,state=fast(q,k,v,**kw)
            return output+1,state
        actual=chunk_with_validation(bad,incorrect,reference,q,q,q,g,g,h,stats,
                                     conditioning_geometries=geometries)
        torch.testing.assert_close(actual[0],q)
        self.assertEqual(stats["fallback"],1)
        self.assertFalse(hasattr(bad,"_qwen4_fla_failed"))

    def test_projection_memory_policy(self):
        from qwen4.h3_pk import projection_plan,MIB
        args=(541,20480,5120)
        self.assertEqual(projection_plan(*args,1024*MIB)[0],5120)
        self.assertEqual(projection_plan(*args,512*MIB)[0],512)
        self.assertEqual(projection_plan(*args,390*MIB)[0],256)
        self.assertEqual(projection_plan(*args,256*MIB),(0,0))
        for free in (390,512,1024):
            tile,estimate=projection_plan(*args,free*MIB)
            self.assertGreater(tile,0)
            self.assertLessEqual(estimate+256*MIB,free*MIB)

    def test_projection_auto_oom_fallback(self):
        from unittest.mock import patch
        from qwen4.h3_pk import H3Key,MIB
        k=H3Key.__new__(H3Key)
        k.R=torch.randn(8,16)
        k.scale=torch.tensor([1.2])
        k.source_mean=torch.randn(8)
        k.target_mean=torch.randn(16)
        x=torch.randn(1,4,8)
        expected=k.project(x,.75)
        with patch("qwen4.h3_pk.projection_free_bytes",return_value=1024*MIB), \
             patch.object(k,"_project_cuda",side_effect=torch.OutOfMemoryError("test")):
            torch.testing.assert_close(k.project(x,.75,device="cuda"),expected,rtol=0,atol=0)

    def test_optional_cuda_projection_fp32_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from qwen4.h3_pk import H3Key
        k=H3Key.__new__(H3Key)
        generator=torch.Generator().manual_seed(14)
        k.R=torch.randn(128,97,generator=generator).bfloat16()
        k.scale=torch.tensor([1.2])
        k.source_mean=torch.randn(128,generator=generator)
        k.target_mean=torch.randn(97,generator=generator)
        x=torch.randn(1,13,128,generator=generator)
        expected=k.project(x,.8)
        centered=x-k.source_mean
        for tile in (97,32,16):
            actual=k._project_cuda(centered,k.scale*.8,k.target_mean,torch.device("cuda"),tile)
            self.assertEqual(actual.device.type,"cpu")
            self.assertEqual(actual.dtype,torch.float32)
            torch.testing.assert_close(actual,expected,rtol=2e-4,atol=1e-4)

    def test_projection_strength(self):
        from qwen4.h3_pk import H3Key, TARGET
        k=H3Key.__new__(H3Key)
        k.R=torch.ones(2,TARGET)
        k.scale=torch.tensor([2.])
        k.source_mean=torch.tensor([1.,1.])
        k.target_mean=torch.full((TARGET,),3.)
        x=torch.tensor([[[2.,3.]]])
        torch.testing.assert_close(k.project(x,1),torch.full((1,1,TARGET),9.))
        torch.testing.assert_close(k.project(x,0),torch.full((1,1,TARGET),3.))


if __name__ == "__main__":
    unittest.main()
