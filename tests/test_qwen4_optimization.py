"""Tests of Qwen4 grouped scheduling, leased fallback and optional CUDA kernels."""
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable")
class OptimizationTests(unittest.TestCase):
    def test_fixed_size_gpu_tile_schedule(self):
        from qwen4.grouped_experts import make_plan
        for count in (1, 17, 128):
            ids = torch.randint(0, 11, (count, 8), generator=torch.Generator().manual_seed(42))
            order, offsets, starts, tile_expert = make_plan(ids, 11)
            assignments = []
            flat = ids.flatten()
            for tile, expert in enumerate(tile_expert.tolist()):
                if expert >= 11:
                    continue
                start = int(offsets[expert]) + (tile - int(starts[expert])) * 16
                end = min(start + 16, int(offsets[expert+1]))
                rows = order[start:end].long()
                self.assertTrue((flat[rows] == expert).all())
                assignments.extend(rows.tolist())
            self.assertEqual(sorted(assignments), list(range(ids.numel())))

    def test_prefill_tile_selection_requires_material_improvement(self):
        from qwen4.grouped_experts import select_tile
        self.assertEqual(select_tile({(32,64):1.,(64,64):.97}),(32,64))
        self.assertEqual(select_tile({(32,64):1.,(64,64):.6}),(64,64))

    def test_staged_bank_cast_once_per_projection_and_reference_parity(self):
        from qwen4.runtime import PackedBank, RoutedExperts
        from torch import nn
        from torch.nn import functional as F
        active = []
        class Bank(nn.Module):
            def __init__(self, w):
                super().__init__()
                self.register_buffer("weight", w)
                self.casts = 0
            @contextmanager
            def _cast_bank(self, x):
                self.assert_no_overlap()
                active.append(self)
                self.casts += 1
                try:
                    yield self.weight, None
                finally:
                    active.pop()
            def assert_no_overlap(self):
                if active:
                    raise AssertionError("overlapping bank lease")
            def _expert_linear_impl(self, x, w, bias, i):
                if active != [self]:
                    raise AssertionError("expert used outside lease")
                return F.linear(x, w[i])
            def expert_linear(self, x, i):
                with self._cast_bank(x) as (w,b):
                    return self._expert_linear_impl(x,w,b,i)
        torch.manual_seed(3)
        gate, down = torch.randn(4, 16, 8), torch.randn(4, 8, 8)
        g = PackedBank([Bank(gate[[0,3]]), Bank(gate[[1,2]])], [(0,0),(1,0),(1,1),(0,1)])
        d = PackedBank([Bank(down[[1,3]]), Bank(down[[0,2]])], [(1,0),(0,0),(1,1),(0,1)])
        model = RoutedExperts(g,d,F.silu,4)
        for n in (1,5,33):
            x = torch.randn(n,8)
            ids = torch.tensor([[3,1,0,2]]).expand(n,-1).clone()
            scores = torch.rand(n,4)
            model.execution = "reference"
            expected = model(x,ids,scores)
            for b in (*g.banks,*d.banks): b.casts = 0
            model.execution = "staged"
            torch.testing.assert_close(model(x,ids,scores), expected)
            self.assertEqual([b.casts for b in (*g.banks,*d.banks)], [1,1,1,1])
            self.assertEqual(active, [])

    def test_ple_reference_dilation(self):
        from qwen4.ple_conv import fused_conv, reference_conv
        from torch.nn import functional as F
        for width in (2,4,7):
            for dilation in (1,3,5):
                x = torch.randn(2,16,19).transpose(1,2).contiguous().transpose(1,2)
                w = torch.randn(16,width)
                padded = F.pad(x, ((width-1)*dilation,0))
                expected = F.silu(F.conv1d(padded,w[:,None],groups=16,dilation=dilation))
                torch.testing.assert_close(reference_conv(x,w,dilation), expected)
                torch.testing.assert_close(fused_conv(x,w,dilation), expected)

    def test_cuda_ple(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from qwen4.ple_conv import fused_conv, reference_conv, triton
        if triton is None:
            self.skipTest("Triton required")
        for dtype in (torch.float16,torch.bfloat16):
            for n in (1,4,19,256):
                x = torch.randn(1,n,8192,device="cuda",dtype=dtype).transpose(1,2)
                w = torch.randn(8192,4,device="cuda",dtype=dtype)
                torch.testing.assert_close(fused_conv(x,w,3), reference_conv(x,w,3),rtol=.02,atol=.01)

    def test_fp8_relative_scale_storage(self):
        from qwen4.grouped_experts import relative_scale_storage
        source = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn)
        storage, is_fp8 = relative_scale_storage(source)
        self.assertTrue(is_fp8)
        self.assertEqual(storage.dtype, torch.uint8)
        self.assertEqual(storage.data_ptr(), source.data_ptr())
        self.assertEqual(storage.nbytes, source.nbytes)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            source = torch.ones(16, dtype=dtype)
            storage, is_fp8 = relative_scale_storage(source)
            self.assertFalse(is_fp8)
            self.assertIs(storage, source)

    def test_cuda_fp8_relative_scale_decode(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from qwen4.grouped_experts import triton, relative_scale_storage
        if triton is None:
            self.skipTest("Triton required")
        from qwen4.grouped_experts import _decode_e4m3fn_test_kernel
        # Exercise every E4M3FN byte (including subnormals, signed zeros,
        # exponent-15 finite values, and NaNs), plus a masked tail.
        raw = torch.arange(256, dtype=torch.int32, device="cuda").to(torch.uint8)
        for n in (253, 256):
            source = raw[:n].view(torch.float8_e4m3fn)
            storage, is_fp8 = relative_scale_storage(source)
            self.assertTrue(is_fp8)
            result = torch.empty(n, device="cuda", dtype=torch.float32)
            _decode_e4m3fn_test_kernel[(triton.cdiv(n, 128),)](
                storage, result, n, 128)
            torch.testing.assert_close(result, source.float(),
                                       rtol=0, atol=0, equal_nan=True)
            self.assertTrue(torch.signbit(result[0]) == torch.signbit(source.float()[0]))
            self.assertTrue(torch.signbit(result[128]) == torch.signbit(source.float()[128]))

    def test_cuda_packed_expert_kernels(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from qwen4.grouped_experts import triton, eligible, grouped_decode
        if triton is None:
            self.skipTest("Triton required")
        try:
            from comfy_kitchen.tensor.w4a8_int8 import AsymW4A8Int8Layout, w4a8_int8_linear
            from comfy_kitchen.backends.cuda import quantize_int8_convrot_staged
        except ImportError:
            self.skipTest("Native Kitchen required")
        from qwen4.runtime import PackedBank, RoutedExperts
        from torch import nn
        import dataclasses
        class Bank(nn.Module):
            def __init__(self, e,n,k,bits):
                super().__init__()
                self.num_experts,self.out_features,self.in_features = e,n,k
                self.quant_format = "w3a8_int8" if bits == 3 else "asym_w4a8_int8"
                self._full_precision_mm = False
                self.bias = None
                q,p = AsymW4A8Int8Layout.quantize(
                    torch.randn(e*n,k,device="cuda",dtype=torch.bfloat16)*.03,
                    group_size=16,convrot_groupsize=256,bits=bits,
                    scale_dtype=torch.float8_e4m3fn)
                if p.scale.dtype != torch.float8_e4m3fn:
                    raise AssertionError("Packed expert regression must exercise E4M3FN scales")
                self.weight = SimpleNamespace(_qdata=q,_params=p)
            @contextmanager
            def _cast_bank(self,x):
                yield self.weight,None
            def _expert_linear_impl(self,x,w,b,i):
                n=self.out_features
                r=slice(i*n,(i+1)*n)
                p=w._params
                return w4a8_int8_linear(x,w._qdata[r],p.scale[r],p.s_channel[r],
                                        p.codebook,group_size=16,convrot_groupsize=256,
                                        out_dtype=x.dtype)
            def expert_linear(self,x,i):
                return self._expert_linear_impl(x,self.weight,None,i)
        for bits in (3,4):
            g=PackedBank([Bank(2,512,256,bits),Bank(2,512,256,bits)],[(0,0),(1,0),(1,1),(0,1)])
            d=PackedBank([Bank(2,256,256,bits),Bank(2,256,256,bits)],[(1,0),(0,0),(1,1),(0,1)])
            model=RoutedExperts(g,d,torch.nn.functional.silu,4)
            for n in (1,2,8,17,65):
                x=torch.randn(n,256,device="cuda",dtype=torch.bfloat16)
                ids=torch.stack([torch.randperm(4,device="cuda")[:2] for _ in range(n)])
                scores=torch.rand(n,2,device="cuda",dtype=x.dtype)
                self.assertTrue(eligible(g,x))
                self.assertTrue(eligible(d,x))
                expected=model.reference_forward(x,ids,scores)
                result=grouped_decode(g,d,x,ids,scores,model.act_fn)
                torch.testing.assert_close(result,expected,rtol=.06,atol=.05)
            for bank in (*g.banks,*d.banks):
                self.assertTrue(getattr(bank,"_qwen4_dp4a_used",False),
                                "Packed DP4A must actually dispatch on CUDA")
                self.assertFalse(getattr(bank,"_qwen4_dp4a_failed",False))
            self.assertFalse(getattr(d,"_qwen4_reduce_failed",False))
            # Whole-bank geometry exercises the tuned prefill path, unlike
            # the multi-page cases above. Require parity and actual selection.
            from qwen4.grouped_experts import prefill_gemm_mode,_GEMM_TILES
            g=PackedBank([Bank(4,512,256,bits)],[(0,i) for i in range(4)])
            d=PackedBank([Bank(4,256,256,bits)],[(0,i) for i in range(4)])
            x=torch.randn(128,256,device="cuda",dtype=torch.bfloat16)
            ids=torch.stack([torch.randperm(4,device="cuda")[:2] for _ in range(128)])
            scores=torch.rand(128,2,device="cuda",dtype=x.dtype)
            base=grouped_decode(g,d,x,ids,scores,torch.nn.functional.silu)
            with prefill_gemm_mode("tuned"):
                actual=grouped_decode(g,d,x,ids,scores,torch.nn.functional.silu)
            torch.testing.assert_close(actual,base,rtol=0,atol=0)
            self.assertTrue(any(k[3]==bits for k in _GEMM_TILES))


    def test_sparse_attention_selection_and_duplicates(self):
        from qwen4.qsa import selected_attention
        import torch.nn.functional as F
        torch.manual_seed(7)
        q=torch.randn(1,4,3,16)
        k=torch.randn(1,2,31,16)
        v=torch.randn_like(k)
        ids=torch.tensor([[[0,3,3,7,12,-1,31],[5,8,1,2,2,-1,31],[10,11,12,15,17,17,-1]]])
        mask=torch.zeros(1,1,3,31,dtype=torch.bool)
        for i,row in enumerate(ids[0]):
            for token in row.tolist():
                if 0<=token<31:
                    mask[0,0,i,token]=True
        expected=F.scaled_dot_product_attention(q,k.repeat_interleave(2,dim=1),
                v.repeat_interleave(2,dim=1),attn_mask=mask,scale=.25).transpose(1,2)
        torch.testing.assert_close(selected_attention(q,k,v,ids,.25),expected,rtol=1e-5,atol=1e-6)
        self.assertIsNone(selected_attention(q,k,v,torch.full_like(ids,-1),.25))

    def test_native_format_geometry_and_mtp_auto_policy(self):
        from qwen4.grouped_experts import _geometry
        from qwen4.mtp import should_disable_mtp
        from qwen4.kernel_errors import fatal_cuda_error
        for bits, fmt in ((3,"w3a8_int8"),(4,"asym_w4a8_int8")):
            bank=SimpleNamespace(num_experts=2,in_features=256,out_features=16,
                                 _full_precision_mm=False,bias=None,quant_format=fmt)
            weight=SimpleNamespace(_qdata=torch.zeros(32,256*bits//8,dtype=torch.int8),
                   _params=SimpleNamespace(scale=torch.ones(32,16),s_channel=torch.ones(32),
                                          codebook=torch.ones(2**bits),group_size=16,
                                          convrot_groupsize=256))
            self.assertEqual(_geometry(weight,bank)[:4],(256,16,bits,16))
            weight._params.codebook=None
            self.assertIsNone(_geometry(weight,bank))
        bank.quant_format="int8_tensorwise"
        weight=SimpleNamespace(_qdata=torch.zeros(32,256,dtype=torch.int8),
              _params=SimpleNamespace(scale=torch.ones(32,1),convrot=True,convrot_groupsize=256))
        self.assertEqual(_geometry(weight,bank)[:4],(256,16,8,16))
        weight._params.convrot=False
        self.assertIsNone(_geometry(weight,bank))
        self.assertFalse(should_disable_mtp(1,10,1,15,8,10))
        self.assertTrue(should_disable_mtp(1,10,2,15,8,10))
        self.assertTrue(should_disable_mtp(1,10,.5,15,1,10))
        self.assertTrue(fatal_cuda_error(RuntimeError("CUDA error: illegal memory access")))
        self.assertFalse(fatal_cuda_error(RuntimeError("Triton compilation failed")))

    def test_hyper_math(self):
        from qwen4.hyper import mix, inject, reference_mix, reference_inject, triton
        for device in ["cpu"]+(["cuda"] if torch.cuda.is_available() and triton is not None else []):
            for n in (1,2,65):
                x=torch.randn(1,n,4*128,device=device,dtype=torch.bfloat16)
                g=torch.randn_like(x)
                y=mix(x,g,4,128)
                torch.testing.assert_close(y,reference_mix(x,g,4,128),rtol=.015,atol=.008)
                w=torch.rand(1,n,4,device=device,dtype=x.dtype)*2
                torch.testing.assert_close(inject(x,y,w),reference_inject(x,y,w),rtol=.015,atol=.008)

    def test_decode_lut_exact_integer_grid(self):
        from qwen4.grouped_experts import _host_decode_lut
        for bits in (3,4):
            cb=torch.linspace(-1,1,2**bits)
            scales=torch.arange(256,dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float()
            expected=(scales[:,None]*cb).round().clamp(-127,127).to(torch.int8)
            actual=_host_decode_lut(tuple(cb.tolist()))
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_cuda_fused_expert_reduction(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from qwen4.grouped_experts import reduce_experts, triton
        if triton is None:
            self.skipTest("Triton required")
        for dtype in (torch.float16,torch.bfloat16):
            for n in (1,2,17):
                ids=torch.randint(0,256,(n,8),device="cuda")
                values=torch.randn(n*8,2048,device="cuda",dtype=dtype)
                for scores_dtype in (dtype,torch.float32):
                    scores=torch.rand(n,8,device="cuda",dtype=scores_dtype)
                    torch.testing.assert_close(
                        reduce_experts(values,ids,scores,dtype),
                        reduce_experts(values,ids,scores,dtype,fused=False),rtol=0,atol=0)
