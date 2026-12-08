"""Optional CUDA tests of native decode normalization and dense INT8 GEMV."""
import unittest
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None or not torch.cuda.is_available(),"CUDA required")
class DecodeKernelTests(unittest.TestCase):
    def test_allocator_aware_timing_with_temporary_outputs(self):
        from qwen4.grouped_experts import _graph_kernel_ms, _kernel_timing_backend
        backend=torch.cuda.get_allocator_backend()
        self.assertEqual(_kernel_timing_backend(),backend)
        x=torch.randn((256,256),device="cuda")
        for _ in range(4):
            ms=_graph_kernel_ms(lambda: (x.square()+1).sum(dim=-1),
                                x.device,repeats=4)
            self.assertGreater(ms,0)
        torch.cuda.synchronize()

    def test_async_timing_never_constructs_graph(self):
        from unittest.mock import patch
        from qwen4.grouped_experts import _graph_kernel_ms
        x=torch.ones(256,device="cuda")
        with patch("qwen4.grouped_experts._kernel_timing_backend",
                   return_value="cudaMallocAsync"), patch.object(
                       torch.cuda,"CUDAGraph",side_effect=AssertionError("unexpected graph")):
            self.assertGreater(_graph_kernel_ms(lambda: x+1,x.device,repeats=4),0)

    def test_dense_dp4a_matches_integer_reference(self):
        from qwen4.decode_quant import dense_dp4a,triton
        if triton is None or torch.version.hip is not None:
            self.skipTest("NVIDIA Triton required")
        gen=torch.Generator(device="cuda").manual_seed(419)
        for n,k in ((128,2048),(521,512),(1024,256)):
            x=torch.randint(-127,128,(1,k),device="cuda",dtype=torch.int8,generator=gen)
            w=torch.randint(-127,128,(n,k),device="cuda",dtype=torch.int8,generator=gen)
            xs=torch.tensor([1./128],device="cuda")
            scale=torch.rand(n,device="cuda",generator=gen)*.01
            # All sums fit exactly in FP32 for these operand ranges.
            total=(w.float()*x.float()).sum(-1)
            for dtype in (torch.float16,torch.bfloat16):
                expected=(total*xs*scale).to(dtype).reshape(1,n)
                for tile in ((8,64),(16,64),(8,128)):
                    torch.testing.assert_close(dense_dp4a(x,w,xs,scale,dtype,tile),
                                               expected,rtol=0,atol=0)

    def test_managed_rms_matches_reference(self):
        from qwen4.decode_norm import managed_rms,triton
        if triton is None or torch.version.hip is not None:
            self.skipTest("NVIDIA Triton required")
        gen=torch.Generator(device="cuda").manual_seed(420)
        for h,g in ((2048,2048),(8192,2048),(2048,128)):
            mod=SimpleNamespace(group_size=g,eps=1e-6,training=False)
            w=torch.rand(h,device="cuda",generator=gen).bfloat16()*.1
            for _ in range(3):
                x=torch.randn((1,1,h),device="cuda",generator=gen).bfloat16()
                def ref():
                    v=x.float().reshape(-1,g)
                    v=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+mod.eps)
                    return (v.reshape(x.shape)*(1+w.float())).to(x.dtype)
                torch.testing.assert_close(managed_rms(mod,x,w,ref),ref(),rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
