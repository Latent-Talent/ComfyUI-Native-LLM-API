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
        c.device=torch.device("cpu")
        c.segments={}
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
