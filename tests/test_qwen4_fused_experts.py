"""GPU-only regression tests for the packed W3A8 fused decode kernels.

Uses canonical packed INT3 bytes and the Kitchen-compatible INT8 grid. No
checkpoint download, ComfyUI server or full model required. The runtime also
checks exact output parity on actual banks before selecting a fused path.
"""
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None or not torch.cuda.is_available(),"CUDA required")
class FusedExpertTests(unittest.TestCase):
    def setUp(self):
        from qwen4 import grouped_experts as kernels
        if kernels.triton is None or torch.version.hip is not None:
            self.skipTest("NVIDIA Triton required")
        self.k=kernels
        self.device=torch.device("cuda")
        self.gen=torch.Generator(device=self.device).manual_seed(137)
        self.experts=8
        self.route=torch.stack((torch.zeros(self.experts,dtype=torch.int32,device=self.device),
                                torch.arange(self.experts,dtype=torch.int32,device=self.device)),dim=1)
        self.lut=kernels._host_decode_lut((-1.,-.7,-.4,-.1,.1,.4,.7,1.)).to(self.device)

    def weights(self,n,k):
        rows=self.experts*n
        w=torch.randint(-128,128,(rows,k*3//8),dtype=torch.int8,device=self.device,generator=self.gen)
        rel=torch.randint(56,104,(rows,k//16),dtype=torch.uint8,device=self.device,generator=self.gen)
        channel=torch.rand(rows,device=self.device,generator=self.gen)*.01+.002
        return w,rel,channel

    def activations(self,rows,k):
        x=torch.randint(-127,128,(rows,k),dtype=torch.int8,device=self.device,generator=self.gen)
        scale=torch.rand(rows,device=self.device,generator=self.gen)*.003+.001
        return x,scale

    def baseline_projection(self,x,xs,w,rel,channel,ids,n,k,first,dtype):
        triton=self.k.triton
        y=torch.empty((ids.numel(),n),device=self.device,dtype=dtype)
        self.k._grouped_dp4a[(ids.numel(),triton.cdiv(n,8))](
            x.view(torch.int32),xs,w,rel,channel,self.lut,self.route,ids,y,
            K=k,N=n,ROW_BYTES=k*3//8,BITS=3,GROUP=0,TOPK=ids.shape[-1],
            FIRST=first,BN=8,BK4=64,num_warps=4)
        return y

    def test_pair_projection_reuse_and_mma(self):
        triton=self.k.triton
        k,n=256,128
        w,rel,channel=self.weights(n,k)
        for rows in ([[0,1,2],[3,4,5]],[[0,1,2],[2,3,0]],[[0,1,2],[2,1,0]]):
            ids=torch.tensor(rows,dtype=torch.long,device=self.device)
            for dtype in (torch.float16,torch.bfloat16):
                for first in (True,False):
                    x,xs=self.activations(2 if first else ids.numel(),k)
                    expected=self.baseline_projection(x,xs,w,rel,channel,ids,n,k,first,dtype)
                    actual=torch.empty_like(expected)
                    self.k._pair_expert_mma[(ids.numel(),triton.cdiv(n,32))](
                        x,xs,w,rel,channel,self.lut,self.route,ids,actual,
                        K=k,N=n,TOPK=ids.shape[-1],FIRST=first,BN=32,BK=64,
                        num_warps=4,enable_fp_fusion=False)
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                    if not first:
                        self.k._pair_down_reuse[(ids.numel(),triton.cdiv(n,8))](
                            x.view(torch.int32),xs,w,rel,channel,self.lut,self.route,ids,actual,
                            K=k,N=n,TOPK=ids.shape[-1],BN=8,BK4=64,num_warps=4,enable_fp_fusion=False)
                        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_gate_up_swiglu(self):
        triton=self.k.triton
        ids=torch.tensor([[6,1,4,0,7]],dtype=torch.long,device=self.device)
        k,h=256,128
        w,rel,channel=self.weights(2*h,k)
        x,xs=self.activations(1,k)
        for dtype in (torch.float16,torch.bfloat16):
            projection=self.baseline_projection(x,xs,w,rel,channel,ids,2*h,k,True,dtype)
            g,u=projection.chunk(2,dim=-1)
            expected=torch.nn.functional.silu(g)*u
            out=torch.empty_like(expected)
            for bn,bk4,warps in self.k._FUSED_GATE_CANDIDATES:
                self.k._w3a8_gate_swiglu[(ids.numel(),triton.cdiv(h,bn))](
                    x.view(torch.int32),xs,w,rel,channel,self.lut,self.route,ids,out,
                    K=k,H=h,BN=bn,BK4=bk4,num_warps=warps,enable_fp_fusion=False)
                # libdevice SiLU may differ by a final low-precision ULP.
                # Production activation is more conservative: exact parity or
                # the candidate is not selected for that checkpoint.
                torch.testing.assert_close(out,expected,rtol=.009,atol=.0002)

    def test_down_projection_ordered_reduction(self):
        triton=self.k.triton
        k,n=256,128
        w,rel,channel=self.weights(n,k)
        for ids_list in ([6,1,4,0,7],[7,6,5,4,3,2,1,0]):
            ids=torch.tensor([ids_list],dtype=torch.long,device=self.device)
            scores=torch.rand(ids.shape,device=self.device,generator=self.gen)
            scores=scores/scores.sum(-1,keepdim=True)
            order=ids.argsort(dim=-1,stable=True).contiguous()
            x,xs=self.activations(ids.numel(),k)
            for dtype in (torch.float16,torch.bfloat16):
                values=self.baseline_projection(x,xs,w,rel,channel,ids,n,k,False,dtype)
                expected=self.k.reduce_experts(values,ids,scores,dtype,fused=False)
                out=torch.empty_like(expected)
                for bn,bk4,warps in self.k._FUSED_DOWN_CANDIDATES:
                    self.k._w3a8_down_reduce[(triton.cdiv(n,bn),)](
                        x.view(torch.int32),xs,w,rel,channel,self.lut,self.route,ids,scores,
                        order,out,K=k,N=n,TOPK=ids.shape[-1],E=triton.next_power_of_2(ids.shape[-1]),
                        BN=bn,BK4=bk4,num_warps=warps,enable_fp_fusion=False)
                    torch.testing.assert_close(out,expected,rtol=0,atol=0)


    def test_pair_fused_experts(self):
        triton=self.k.triton
        ids=torch.tensor([[6,1,4,0,7],[3,2,1,7,5]],dtype=torch.long,device=self.device)
        topk=ids.shape[-1]
        k,h=256,128
        w,rel,channel=self.weights(2*h,k)
        x,xs=self.activations(2,k)
        projection=self.baseline_projection(x,xs,w,rel,channel,ids,2*h,k,True,torch.bfloat16)
        g,u=projection.chunk(2,dim=-1)
        expected=torch.nn.functional.silu(g)*u
        out=torch.empty_like(expected)
        self.k._w3a8_gate_swiglu[(ids.numel(),triton.cdiv(h,4))](
            x.view(torch.int32),xs,w,rel,channel,self.lut,self.route,ids,out,
            K=k,H=h,BN=4,BK4=32,TOPK=topk,num_warps=4,enable_fp_fusion=False)
        torch.testing.assert_close(out,expected,rtol=.009,atol=.0002)
        w,rel,channel=self.weights(h,k)
        x,xs=self.activations(ids.numel(),k)
        scores=torch.rand(ids.shape,device=self.device,generator=self.gen)
        scores=scores/scores.sum(-1,keepdim=True)
        order=ids.argsort(dim=-1,stable=True).contiguous()
        values=self.baseline_projection(x,xs,w,rel,channel,ids,h,k,False,torch.bfloat16)
        expected=self.k.reduce_experts(values,ids,scores,torch.bfloat16,fused=False)
        out=torch.empty_like(expected)
        self.k._w3a8_down_reduce[(triton.cdiv(h,4),2)](
            x.view(torch.int32),xs,w,rel,channel,self.lut,self.route,ids,scores,
            order,out,K=k,N=h,TOPK=topk,E=triton.next_power_of_2(topk),
            BN=4,BK4=32,num_warps=4,enable_fp_fusion=False)
        torch.testing.assert_close(out,expected,rtol=0,atol=0)


    def test_pair_gate_weight_reuse(self):
        triton=self.k.triton
        k,h=256,128
        w,rel,channel=self.weights(2*h,k)
        x,xs=self.activations(2,k)
        for routes in (
                [[0,1,2,3],[4,5,6,7]],
                [[0,1,2,3],[3,6,1,7]],
                [[0,1,2,3],[3,2,1,0]],
                [[6,1,4,0,7],[3,2,1,7,5]]):
            ids=torch.tensor(routes,dtype=torch.long,device=self.device)
            for dtype in (torch.float16,torch.bfloat16):
                expected=torch.empty((ids.numel(),h),device=self.device,dtype=dtype)
                out=torch.full_like(expected,float("nan"))
                for bn,bk4,warps in self.k._FUSED_GATE_CANDIDATES:
                    for fn,dst in ((self.k._w3a8_gate_swiglu,expected),
                                   (self.k._w3a8_gate_swiglu_reuse,out)):
                        fn[(ids.numel(),triton.cdiv(h,bn))](
                            x.view(torch.int32),xs,w,rel,channel,self.lut,self.route,ids,dst,
                            K=k,H=h,BN=bn,BK4=bk4,TOPK=ids.shape[-1],
                            num_warps=warps,enable_fp_fusion=False)
                    torch.testing.assert_close(out,expected,rtol=0,atol=0)

    def test_dense_pair_weight_reuse(self):
        from qwen4.decode_quant import dense_pair_dp4a,dense_dp4a
        k,n=512,257
        x,xs=self.activations(2,k)
        w=torch.randint(-127,128,(n,k),device=self.device,dtype=torch.int8,generator=self.gen)
        scale=torch.rand(n,device=self.device,generator=self.gen)*.01
        for dtype in (torch.float16,torch.bfloat16):
            expected=torch.cat([dense_dp4a(x[i:i+1],w,xs[i:i+1],scale,dtype,(8,64)) for i in range(2)],0)
            torch.testing.assert_close(dense_pair_dp4a(x,w,xs,scale,dtype),expected,rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
