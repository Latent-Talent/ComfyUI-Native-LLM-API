import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable")
class H3Tests(unittest.TestCase):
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
