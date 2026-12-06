"""Regression coverage of native decode compiler ownership and state semantics."""
import unittest
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import Mock
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class CompilerTests(unittest.TestCase):
    def test_nested_kitchen_pause_preserves_outer_state(self):
        from qwen4.decode_compiler import _AllocationContext
        compiler=SimpleNamespace(_recorder=Mock(),recording_segment=False)
        ctx=_AllocationContext(compiler,nullcontext())
        with ctx:
            with ctx:
                pass
        self.assertEqual(compiler._recorder.pause.call_count,2)
        compiler._recorder.resume.assert_not_called()
        compiler._recorder.reset_mock()
        compiler.recording_segment=True
        with ctx:
            with ctx:
                pass
        self.assertEqual(compiler._recorder.pause.call_count,1)
        self.assertEqual(compiler._recorder.resume.call_count,1)

    def _compiler(self, bad_capture=False):
        from qwen4.decode_compiler import DecodeCompiler
        from types import SimpleNamespace
        c=DecodeCompiler.__new__(DecodeCompiler)
        c.mode="graph"
        c.qsa_enabled=False
        c.device=torch.device("cpu")
        c.segments={}
        c.module_walks={}
        c._eligible=lambda layer,x: True
        c.active=True
        c.inside=False
        c.recording_segment=False
        c._recorder=Mock()
        c.mm=SimpleNamespace(synchronize=lambda:None)
        warmed=set()
        def drop(proxy):
            del proxy._comfy_graph
        def pop(queue,device,module,dtype=None,core=None,enable_graph=False,malloc_scope=None):
            queue.pop(0)
            if module is None:
                return
            graph=getattr(module,"_comfy_graph",None)
            if graph is not None:
                graph["replay"]()
            elif module in warmed and enable_graph:
                module._comfy_graph={"replay":core}
                core()
                if bad_capture:
                    c._bad_state.add_(1)
            else:
                core()
                warmed.add(module)
            queue[0]=(None,(module,[]))
        c.native=SimpleNamespace(prefetch_queue_pop=pop,GRAPH_WARMED_MODULES=warmed,_drop_graph=drop)
        return c

    def test_first_capture_validation_advances_recurrent_state_once(self):
        c=self._compiler()
        layer=SimpleNamespace(_v_block=(1,2,3))
        state=torch.zeros(1,dtype=torch.int64)
        def forward(x):
            state.add_(1)
            return x+state
        for i in range(1,6):
            x=torch.full((1,1,4),float(i))
            result=c.run(layer,x,"recurrent",forward,(state,))
            torch.testing.assert_close(result,x+i)
            self.assertEqual(int(state.item()),i)
        seg=next(iter(c.segments.values()))
        self.assertTrue(seg.verified)
        self.assertEqual(seg.captures,1)
        self.assertEqual(seg.replays,3)
        self.assertFalse(seg.disabled)
        self.assertIsNone(seg.queue)

    def test_replay_uses_changing_auxiliary_inputs(self):
        c=self._compiler()
        layer=SimpleNamespace(_v_block=(1,2,3))
        state=torch.zeros(1,dtype=torch.int64)
        def forward(x,position,mask):
            state.add_(position)
            return x+state+mask
        total=0
        for i in range(1,6):
            x=torch.ones(1,1,4)
            pos=torch.tensor([i])
            mask=torch.tensor([2*i])
            total+=i
            y=c.run(layer,x,"qsa",forward,(state,),inputs=(pos,mask))
            torch.testing.assert_close(y,x+total+2*i)
            self.assertEqual(state.item(),total)
        seg=c.segments[(id(layer),"qsa")]
        self.assertTrue(seg.verified)
        self.assertEqual(seg.replays,3)

    def test_failed_capture_parity_preserves_eager_state_and_disables(self):
        c=self._compiler(bad_capture=True)
        layer=SimpleNamespace(_v_block=(1,2,3))
        state=torch.zeros(1,dtype=torch.int64)
        c._bad_state=state
        def forward(x):
            state.add_(1)
            return x+state
        x=torch.ones(1,1,4)
        for i in range(1,4):
            result=c.run(layer,x,"recurrent",forward,(state,))
            torch.testing.assert_close(result,x+i)
            self.assertEqual(int(state.item()),i)
        seg=next(iter(c.segments.values()))
        self.assertTrue(seg.disabled)
        self.assertFalse(hasattr(seg.proxy,"_comfy_graph"))

    def test_graph_group_headroom(self):
        from qwen4.decode_compiler import admitted_group_size
        self.assertEqual(admitted_group_size(3,0),1)
        self.assertEqual(admitted_group_size(3,512<<20),2)
        self.assertEqual(admitted_group_size(3,1<<30),3)
        self.assertEqual(admitted_group_size(4,2<<30),4)
        self.assertEqual(admitted_group_size(1,8<<30),1)

    def test_recurrent_group_boundaries(self):
        from qwen4.decode_compiler import recurrent_groups
        layers=[SimpleNamespace(layer_type=k,ple=p) for k,p in (
            ("linear_attention",None),("linear_attention",None),("linear_attention",None),
            ("indexed_attention",None),("linear_attention",None),("linear_attention",object()),
            ("linear_attention",None),("linear_attention",None),("linear_attention",None),
            ("linear_attention",None))]
        self.assertEqual(recurrent_groups(layers,3),{0:(0,1,2),6:(6,7,8)})
        self.assertEqual(recurrent_groups(layers,2),{0:(0,1),6:(6,7),8:(8,9)})
        self.assertEqual(recurrent_groups(layers,1),{})

    def test_grouped_forward_replays_all_layers_once_and_respects_boundaries(self):
        from unittest.mock import patch
        from torch import nn
        class Layer(nn.Module):
            def __init__(self,index,kind):
                super().__init__()
                self.index=index
                self.layer_type=kind
                self.ple=None
                self._v_block=(index,0,1)
            def forward(self,x,cache=None,**kw):
                cache[self.index].add_(1)
                return x*2+cache[self.index]
        layers=nn.ModuleList([Layer(i,kind).eval() for i,kind in enumerate(
            ("linear_attention","linear_attention","linear_attention","indexed_attention","linear_attention"))])
        cache=[torch.zeros(1,dtype=torch.int64) for _ in layers]
        c=self._compiler()
        c.enabled=True
        c.owned=False
        c.group_size=3
        c.originals=[]
        c.completed={}
        c.runtime=SimpleNamespace(transformer=SimpleNamespace(layers=layers,config=SimpleNamespace()))
        native_pop=c.native.prefetch_queue_pop
        roots=[]
        def record_pop(queue,*args,**kwargs):
            if isinstance(queue[1],list):
                roots.append(tuple(queue[1]))
            return native_pop(queue,*args,**kwargs)
        c.native.prefetch_queue_pop=record_pop
        with patch("qwen4.decode_compiler.recurrent_tensors",
                   side_effect=lambda cache,index,device:(cache[index],)):
            with c:
                for i in range(1,6):
                    x=torch.full((1,1,4),float(i))
                    for layer in layers:
                        x=layer(x,cache=cache)
                    self.assertFalse(c.completed)
                    expected=torch.full_like(x,float(i))
                    for _ in layers:
                        expected=expected*2+i
                    torch.testing.assert_close(x,expected,rtol=0,atol=0)
                    self.assertEqual([int(t.item()) for t in cache],[i]*5)
                seg=c.segments[(id(layers[0]),"recurrent_group")]
                self.assertEqual(seg.roots,tuple(layers[:3]))
                self.assertEqual(seg.captures,1)
                self.assertEqual(seg.replays,3)
                self.assertTrue(seg.verified)
                self.assertEqual(roots,[tuple(layers[:3])]*5)
                # Output recording cannot silently bypass intermediate layers.
                x=torch.ones((1,1,4))
                self.assertIsNone(c.try_group((0,1,2),x,{"cache":cache,"output_hidden_states":True}))
                self.assertFalse(c.completed)
        self.assertFalse(any(hasattr(layer,"_qwen4_decode_compiler") for layer in layers))

    def test_mixed_group_plan_respects_ple_and_single_qsa(self):
        from qwen4.decode_compiler import mixed_groups
        layers=[SimpleNamespace(layer_type=k,ple=p) for k,p in (
            ("linear_attention",None),("indexed_attention",None),("linear_attention",None),
            ("linear_attention",None),("indexed_attention",None),("indexed_attention",None),
            ("linear_attention",None),("linear_attention",object()),("linear_attention",None),
            ("linear_attention",None))]
        self.assertEqual(mixed_groups(layers,4),{0:(0,1,2,3),5:(5,6),8:(8,9)})
        self.assertEqual(mixed_groups(layers,1),{})

    def test_mixed_graph_updates_all_states_and_dynamic_inputs(self):
        from unittest.mock import patch
        from torch import nn
        class Layer(nn.Module):
            def __init__(self,index,kind):
                super().__init__()
                self.index=index
                self.layer_type=kind
                self.ple=None
                self._v_block=(index,0,1)
            def forward(self,x,cache=None,position_embeddings=None,attention_mask=None,**kw):
                state=cache.layers[self.index].state
                state.add_(1)
                return x*2+state+position_embeddings[0]+attention_mask[0,-1]
        layers=nn.ModuleList([Layer(i,k).eval() for i,k in enumerate(
            ("linear_attention","indexed_attention","linear_attention","linear_attention"))])
        cache=SimpleNamespace(layers=[SimpleNamespace(state=torch.zeros(1,dtype=torch.int64),
            max_cache_len=4) for _ in layers],is_recording_past=lambda i:False)
        c=self._compiler()
        c.enabled=True
        c.owned=False
        c.group_size=4
        c.originals=[]
        c.completed={}
        c.runtime=SimpleNamespace(transformer=SimpleNamespace(layers=layers,config=SimpleNamespace()))
        with patch("qwen4.decode_compiler.recurrent_tensors",
                   side_effect=lambda cache,index,device:(cache.layers[index].state,)), \
             patch("qwen4.static_qsa.static_qsa_tensors",side_effect=lambda layer:(layer.state,)):
            with c:
                c.qsa_enabled=True
                c.plan_groups(4)
                self.assertEqual(c.mixed,{0:(0,1,2,3)})
                for i in range(1,6):
                    x=torch.ones((1,1,4))
                    rope=(torch.tensor([i]),torch.tensor([0]))
                    mask=torch.full((1,5),2*i)
                    for layer in layers:
                        x=layer(x,cache=cache,position_embeddings=rope,attention_mask=mask)
                    self.assertFalse(c.completed)
                    expected=torch.ones_like(x)
                    for _ in layers:
                        expected=expected*2+4*i
                    torch.testing.assert_close(x,expected,rtol=0,atol=0)
                    self.assertEqual([int(l.state.item()) for l in cache.layers],[i]*4)
                seg=c.segments[(id(layers[0]),"mixed_group")]
                self.assertTrue(seg.verified)
                self.assertEqual(seg.replays,3)
                self.assertEqual(seg.roots,tuple(layers))
                self.assertIsNone(c.try_mixed((0,1,2,3),x,{"cache":cache,
                    "position_embeddings":rope,"attention_mask":mask,"output_hidden_states":True}))

    def test_sampling_matches_reference_for_same_seed(self):
        from qwen4.runtime import sample_token
        from qwen4.decode_sampling import DecodeSampler
        for device in ["cpu"]+(["cuda"] if torch.cuda.is_available() else []):
            logits=torch.linspace(-3.,5.,257,device=device).bfloat16()
            for do_sample,top_k,top_p,min_p,rp,pp in (
                (False,0,1.,0.,1.,0.),(True,64,.95,.05,1.,0.),
                (True,0,.85,0.,1.2,.3),(True,64,1.,.05,1.1,-.2)):
                g1=torch.Generator(device=device).manual_seed(123)
                g2=torch.Generator(device=device).manual_seed(123)
                history=[1,2,3,2,255]
                sampler=DecodeSampler(logits,history,g2,do_sample,.8,top_k,top_p,min_p,rp,pp)
                for i in range(8):
                    scores=logits.roll(i)
                    a=sample_token(scores,history,g1,do_sample,.8,top_k,top_p,min_p,rp,pp)
                    b=sampler.sample(scores)
                    self.assertEqual(a,b)
                    history.append(a)
                    sampler.append(b)
