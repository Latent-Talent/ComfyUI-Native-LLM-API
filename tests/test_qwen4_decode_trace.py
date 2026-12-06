"""CPU-only tests of the CUDA activity trace's duration accounting."""
import unittest
from types import SimpleNamespace
from qwen4.decode_trace import interval_summary, summarize


class DecodeTraceTests(unittest.TestCase):
    def test_overlapping_intervals_count_once(self):
        self.assertEqual(interval_summary([(20,30),(0,10),(5,15),(15,17)]),
                         (27.,30.,3.))
        self.assertEqual(interval_summary([]),(0.,0.,0.))
        self.assertEqual(interval_summary([(1,1),(4,2)]),(0.,0.,0.))

    def test_device_activity_is_separate_from_host_api(self):
        def event(name,kind,start,end,index=0):
            return SimpleNamespace(name=name,device_type=SimpleNamespace(name=kind),
                 device_index=index,time_range=SimpleNamespace(start=start,end=end))
        stats=summarize([event("kernel1","CUDA",1000,4000),
                         event("kernel1","CUDA",3000,5000),
                         event("kernel2","CUDA",6000,7000),
                         event("other GPU","CUDA",0,9000,1),
                         event("qwen4.decoder","CUDA",0,12000),
                         event("qwen4.decoder","CPU",0,14000),
                         SimpleNamespace(name="annotated range",device_type=SimpleNamespace(name="CUDA"),
                             device_index=0,is_user_annotation=True,
                             time_range=SimpleNamespace(start=0,end=15000)),
                         event("cudaLaunchKernel","CPU",0,200),
                         event("cudaLaunchKernel","CPU",500,800),
                         event("aten::linear","CPU",0,8000)],0)
        self.assertEqual(stats["gpu_events"],3)
        self.assertEqual(stats["host_phases_ms"],{"qwen4.decoder":14.})
        self.assertEqual(stats["gpu_busy_ms"],5.)
        self.assertEqual(stats["gpu_span_ms"],6.)
        self.assertEqual(stats["gpu_gaps_ms"],1.)
        self.assertEqual(stats["gpu_top"][0],("kernel1",[2,5000.]))
        self.assertEqual(stats["api_top"],[("cudaLaunchKernel",2)])
        self.assertEqual(stats["api_us"]["cudaLaunchKernel"],500.)
