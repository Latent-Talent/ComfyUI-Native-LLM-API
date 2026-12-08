"""CUDA-only direct indexed QSA parity and graph replay tests."""
import unittest

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None or not torch.cuda.is_available(),"CUDA unavailable")
class IndexedDecodeTests(unittest.TestCase):
    def setUp(self):
        from qwen4 import indexed_decode
        if indexed_decode.triton is None:
            self.skipTest("Triton unavailable")
        self.fast=indexed_decode.indexed_attention
        self.device=torch.device("cuda:0")

    def reference(self,q,k,v,ids,scale):
        mask=torch.zeros(k.shape[-2],device=q.device,dtype=torch.bool)
        valid=ids.flatten()
        valid=valid[(valid>=0)&(valid<k.shape[-2])].long()
        mask[valid]=True
        packed=q.reshape(1,k.shape[1],q.shape[1]//k.shape[1],q.shape[-1])
        out=torch.nn.functional.scaled_dot_product_attention(
            packed,k,v,attn_mask=mask.reshape(1,1,1,-1),dropout_p=0.,
            is_causal=False,scale=scale)
        return out.reshape(1,1,q.shape[1],q.shape[-1])

    def test_selected_attention_matches_sdpa(self):
        torch.manual_seed(27)
        for dtype in (torch.float16,torch.bfloat16):
            q=torch.randn(1,16,1,256,device=self.device,dtype=dtype)
            k=torch.randn(1,2,2524,256,device=self.device,dtype=dtype)
            v=torch.randn_like(k)
            for n in (1,17,1499,2048):
                ids=torch.full((1,1,2051),-1,device=self.device,dtype=torch.int32)
                ids[0,0,:n]=torch.randperm(2524,device=self.device)[:n].int()
                actual=self.fast(q,k,v,ids,256**-.5)
                expected=self.reference(q,k,v,ids,256**-.5)
                torch.testing.assert_close(actual,expected,rtol=.015,atol=.003)
            ids.fill_(-1)
            torch.testing.assert_close(self.fast(q,k,v,ids,256**-.5),
                                       torch.zeros_like(q.transpose(1,2)),rtol=0,atol=0)

    def test_precision_modes_against_fp32_reference(self):
        torch.manual_seed(218)
        q=torch.randn(1,16,1,128,device=self.device,dtype=torch.bfloat16)
        k=torch.randn(1,2,257,128,device=self.device,dtype=q.dtype)
        v=torch.randn_like(k)
        ids=torch.full((1,1,131),-1,device=self.device,dtype=torch.int32)
        ids[0,0,:113]=torch.randperm(257,device=self.device)[:113].int()
        ref=self.reference(q.float(),k.float(),v.float(),ids,128**-.5).to(q.dtype)
        for mode in ("legacy","compensated","fp32"):
            actual=self.fast(q,k,v,ids,128**-.5,precision=mode)
            torch.testing.assert_close(actual,ref,rtol=.015,atol=.003)
        ids.fill_(-1)
        for mode in ("compensated","fp32"):
            torch.testing.assert_close(self.fast(q,k,v,ids,128**-.5,precision=mode),
                                       torch.zeros_like(q.transpose(1,2)),rtol=0,atol=0)

    def test_graph_replays_new_indices_and_values(self):
        q=torch.randn(1,16,1,256,device=self.device,dtype=torch.bfloat16)
        k=torch.randn(1,2,256,256,device=self.device,dtype=q.dtype)
        v=torch.randn_like(k)
        ids=torch.arange(128,device=self.device,dtype=torch.int32).reshape(1,1,-1)
        # Compile and warm on a side stream before graph capture.
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.fast(q,k,v,ids,256**-.5)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            out=self.fast(q,k,v,ids,256**-.5)
        for offset in (0,31,128):
            ids.copy_(torch.arange(offset,offset+128,device=self.device,dtype=torch.int32).view_as(ids))
            q.normal_()
            v.normal_()
            graph.replay()
            torch.testing.assert_close(out,self.reference(q,k,v,ids,256**-.5),
                                       rtol=.015,atol=.003)


if __name__=="__main__":
    unittest.main()
