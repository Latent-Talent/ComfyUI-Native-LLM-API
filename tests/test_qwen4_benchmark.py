"""CPU-only checks for the benchmark report and test matrix."""
import unittest
from qwen4.benchmark_node import cases, metrics, summarize, schedule, compare_logits, reference_sampling_ids, benchmark_plan, planned_runs, BASE
from qwen4.loader_settings import validate_settings


class BenchmarkTests(unittest.TestCase):
    def test_syntax_preflight(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from qwen4.benchmark_node import syntax_preflight
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"good.py").write_text("x = 1\n")
            self.assertEqual(syntax_preflight(root),1)
            (root/"bad.py").write_text("@decorator\nx = 1\n")
            with self.assertRaisesRegex(RuntimeError,"syntax preflight failed"):
                syntax_preflight(root)

    def test_matrix(self):
        self.assertEqual(len(cases("allocator")),3)
        self.assertEqual(len(cases("extended")),8)
        for name, changes in cases("extended"):
            validate_settings(**{**BASE,**changes})

    def test_focused_matrix(self):
        for suite in ("qsa_parity", "graph_sweep"):
            self.assertEqual(len(cases(suite)),4)
            for _, changes in cases(suite):
                validate_settings(**{**BASE,**changes})
        order=list(schedule("graph_sweep",2,42))
        self.assertEqual(order,list(schedule("graph_sweep",2,42)))
        self.assertEqual(len(order),12)
        self.assertEqual([x[3] for x in order[:4]],["warmup"]*4)
        for offset in (0,4,8):
            self.assertEqual(len(set(x[0] for x in order[offset:offset+4])),4)
        self.assertEqual(list(schedule("qsa_parity",1,42))[0][0],"eager_reference")

    def test_auto_plan(self):
        plan=benchmark_plan("auto","both",32,5,5)
        self.assertEqual([p["suite"] for p in plan],["encoder_control","encoder_mapped","encoder_lazy","encoder_bundle","encoder_bundle_lazy","encoder_bundle_mapped"])
        self.assertEqual([p["max_new_tokens"] for p in plan],[256]*6)
        self.assertEqual([p["repeats"] for p in plan],[2]*6)
        self.assertEqual([p["allocator"] for p in plan],["native"]*6)
        self.assertEqual([planned_runs(p,42) for p in plan],[6]*6)
        for job in plan:
            for _,changes in cases(job["suite"]):
                validate_settings(**{**BASE,**changes})
        manual=benchmark_plan("graph_sweep","both",256,1,30)
        self.assertEqual([p["allocator"] for p in manual],["native","cudaMallocAsync"])
        self.assertTrue(all(p["max_new_tokens"]==256 and p["timeout_minutes"]==30 for p in manual))

    def test_encoder_benchmark_settings(self):
        from qwen4.benchmark_node import ENCODER_SPEED_SUITES
        for suite in ENCODER_SPEED_SUITES:
            _,changes=cases(suite)[0]
            validate_settings(**{**BASE,**changes})
        self.assertEqual(cases("encoder_lazy")[0][1]["host_embedding_mode"],"lazy")
        self.assertEqual(cases("encoder_bundle_mapped")[0][1]["host_embedding_mode"],"mapped")
        self.assertEqual(cases("encoder_bundle")[0][1]["mtp_override"],"2_graph_ple_deferred_bundle")

    def test_confirmation_combinations(self):
        from qwen4.benchmark_node import PAIR_CONFIRM_SUITES
        for suite in PAIR_CONFIRM_SUITES:
            _,changes=cases(suite)[0]
            validate_settings(**{**BASE,**changes})
        self.assertEqual(cases("confirm_pair_ple_deferred")[0][1]["mtp_override"],"2_graph_ple_deferred")
        self.assertEqual(cases("confirm_pair_ple_deferred_span")[0][1]["decode_graph_group_size"],16)
        self.assertEqual(cases("confirm_pair_hot")[0][1]["mtp_override"],"2_graph_ple_deferred_hot")

    def test_console_result_rates(self):
        from qwen4.benchmark_node import benchmark_result_line
        row=dict(case="pair",context="short",phase="measured",repeat=1,status="ok",
                 verified_steady_tps=108.63,steady_tokens_per_second=99.,
                 decode_tokens_per_second=42.75,prompt_processing_tokens_per_second=60.,
                 wall_tokens_per_second=30.,generated_tokens=128,mtp_acceptance_rate=.9692)
        line=benchmark_result_line(row)
        self.assertIn("steady=108.63 t/s (verified)",line)
        self.assertIn("decode=42.75 t/s",line)
        self.assertIn("prefill=60.00 t/s",line)
        self.assertIn("MTP acceptance=96.9%",line)
        row.pop("verified_steady_tps")
        row["reference_clock_status"]="raw_cuda_disagreement"
        self.assertIn("unverified: raw_cuda_disagreement",benchmark_result_line(row))
        self.assertIsNone(benchmark_result_line(dict(status="running")))

    def test_cycle_metrics(self):
        log=("Qwen4 batched rollback: enabled=True rejections=7 groups=3\n"
             "Qwen4 MTP pair PLE staging: uploads=42\n"
             "Qwen4 MTP request dispatch: {'reuse_down_dispatches': 40, 'tensorcore_dispatches': 0}\n"
             "Qwen4 pair expert rejected: mode=tensorcore first=True test")
        row=metrics(log)
        self.assertEqual(row["mtp_batched_rollback_count"],7)
        self.assertEqual(row["mtp_batched_rollback_groups"],3)
        self.assertEqual(row["mtp_pair_ple_uploads"],42)
        self.assertEqual(row["mtp_request_dispatch"]["reuse_down_dispatches"],40)
        self.assertEqual(len(row["pair_expert_rejections"]),1)

    def test_compact_draft_metrics(self):
        log=("Qwen4 MTP graph admitted: variant=draft_deferred static_target=True draft_graph=True\n"
             "Qwen4 compiler complete: mode=graph steps=10 {'mixed_group': {'replays': 20, 'verified': 2}, 'mtp_draft': {'replays': 3, 'verified': 1}, 'mtp_draft_full': {'replays': 4, 'verified': 1}, 'mtp_draft_double': {'replays': 5, 'verified': 1}} skipped={}\n"
             "Qwen4 MTP deferred draft: enabled=True joined_steps=8")
        row=metrics(log)
        self.assertEqual(row["mtp_graph_replays"],20)
        self.assertEqual(row["mtp_draft_replays"],12)
        self.assertEqual(row["mtp_double_draft_replays"],5)
        self.assertEqual(row["mtp_deferred_joined_steps"],8)

    def test_reference_clock_rate_ignores_adjusted_clock(self):
        from qwen4.benchmark_node import reference_clock_rate
        audit=dict(tokens=200,seconds=dict(monotonic_raw=2.,cuda_event=2.001,perf_counter=2.124),
                   windows_qpc_bounds=dict(lower_seconds=1.999,upper_seconds=2.002))
        self.assertEqual(reference_clock_rate(audit),(100.,"raw_cuda_windows"))
        audit["seconds"]["cuda_event"]=3.
        self.assertEqual(reference_clock_rate(audit),(None,"raw_cuda_disagreement"))

    def test_clock_audit_disagreement(self):
        from qwen4.benchmark_clocks import compare_boundaries
        start={"host":{"perf_counter_ns":1_000_000_000,"monotonic_ns":1_000_000_000,
                       "monotonic_raw_ns":1_000_000_000,"realtime_ns":100_000_000_000},
               "qpc_before":999,"qpc_after":1001}
        end={"host":{"perf_counter_ns":3_000_000_000,"monotonic_ns":3_000_000_000,
                     "monotonic_raw_ns":3_000_000_000,"realtime_ns":102_000_000_000},
             "qpc_before":2999,"qpc_after":3001}
        good=compare_boundaries(start,end,200,2.0,1000)
        self.assertFalse(good["disagreement"])
        self.assertEqual(good["tokens_per_second"]["perf_counter"],100)
        self.assertEqual(good["windows_qpc_status"],"consistent")
        self.assertAlmostEqual(good["windows_qpc_bounds"]["lower_seconds"],1.998)
        end["host"]["perf_counter_ns"]=4_000_000_000
        bad=compare_boundaries(start,end,200,2.0,1000)
        self.assertTrue(bad["disagreement"])
        self.assertIn("perf_counter",bad["outside_windows_qpc_bounds"])
        self.assertAlmostEqual(bad["tokens_per_second"]["perf_counter"],200/3)
        end["host"]["perf_counter_ns"]=3_000_000_000
        end["qpc_after"]=3200
        uncertain=compare_boundaries(start,end,200,2.0,1000)
        self.assertFalse(uncertain["disagreement"])
        self.assertEqual(uncertain["windows_qpc_status"],"wide_bracket")
        missing=compare_boundaries(start,{"host":end["host"]},200,2.0,1000)
        self.assertIsNone(missing["windows_qpc_bounds"])

    def test_clock_audit_cpu_window(self):
        from types import SimpleNamespace
        from qwen4.benchmark_clocks import ClockAudit,clock_audit,begin_window,end_window
        import time
        device=SimpleNamespace(type="cpu")
        audit=ClockAudit(device)
        self.assertIsNone(begin_window("x",device))
        with clock_audit(audit):
            begin_window("x",device)
            time.sleep(.01)
            end_window("x",1)
        self.assertGreater(audit.report()["windows"]["x"]["seconds"]["perf_counter"],0)
        self.assertFalse(audit.report()["unfinished_windows"])

    def test_external_telemetry(self):
        from qwen4.benchmark_telemetry import parse_rows,summarize_samples
        fields=("index","uuid","name","pstate","clocks.current.sm","power.draw")
        a=parse_rows("0, GPU-a, RTX 4090, P0, 2500, 300.5\n1, GPU-b, Other, P8, [N/A], N/A",fields)
        b=parse_rows("0, GPU-a, RTX 4090, P0, 2600, 310",fields)
        samples=[dict(started_epoch=1,ended_epoch=1.1,gpus=a),
                 dict(started_epoch=2,ended_epoch=2.1,gpus=b),
                 dict(started_epoch=3,ended_epoch=3.1,gpus=b)]
        report=summarize_samples(samples,0,2.5)
        self.assertEqual(report["samples"],2)
        self.assertEqual(report["devices"]["GPU-a"]["clocks.current.sm"]["median"],2550)
        self.assertNotIn("power.draw",report["devices"]["GPU-b"])
        self.assertEqual(metrics("Qwen4 steady window: start=1.250000 end=2.500000")["steady_started_epoch"],1.25)

    def test_next_mtp_metrics(self):
        log=("Qwen4 MTP request dispatch: {'reuse_gate_dispatches': 60, 'reuse_gate_modules': 30, 'pair_dense_dispatches': 12}\n"
             "Qwen4 MTP batched head: enabled=True checks=2 calls=200 rejected=False")
        row=metrics(log)
        self.assertEqual(row["mtp_request_dispatch"]["reuse_gate_modules"],30)
        self.assertEqual(row["mtp_batch_head_calls"],200)
        self.assertEqual(row["mtp_batch_head_checks"],2)
        self.assertFalse(row["mtp_batch_head_rejected"])

    def test_varied_prefill_fixture_and_cold_schedule(self):
        from qwen4.benchmark_node import varied_prefill_prompt
        a=varied_prefill_prompt(64,"Answer in detail.",42)
        self.assertEqual(a,varied_prefill_prompt(64,"Answer in detail.",42))
        self.assertNotEqual(a,varied_prefill_prompt(64,"Answer in detail.",43))
        self.assertEqual(len(a.splitlines()),65)
        self.assertEqual(len(set(a.splitlines())),65)
        self.assertTrue(a.endswith("Answer in detail."))
        rows=list(schedule("mtp_prefill",1,42))
        self.assertEqual(len(rows),12)
        for cold,warm in zip(rows[4::2],rows[5::2]):
            self.assertEqual(cold[:3],warm[:3])
            self.assertEqual((cold[3],warm[3]),("cold","measured"))

    def test_prefill_and_mtp_steady_metrics(self):
        log=("Qwen4 prefill rows: hits=7 backing_reads=13 exposed_host_wait_ms=12.50\n"
             "Qwen4 MTP prefill breakdown: target 0.500s; draft 0.250s\n"
             "Qwen4 MTP prefill: 1200 tokens in 0.800s (1500.00 tokens/s)\n"
             "Qwen4 MTP steady decode: 300 tokens in 3.000s (100.00 tokens/s; excludes first 30 tokens)\n"
             "Qwen4 MTP complete: 330 tokens in 4.000s (82.50 tokens/s), accepted=150/180")
        row=metrics(log)
        self.assertEqual(row["steady_tokens_per_second"],100.)
        self.assertEqual(row["prompt_processing_tokens_per_second"],1500.)
        self.assertEqual(row["mtp_target_prefill_seconds"],.5)
        self.assertEqual(row["mtp_draft_prefill_seconds"],.25)
        self.assertEqual(row["prefill_ple_hit_rate"],.35)
        self.assertEqual(row["prefill_exposed_host_wait_ms"],12.5)

    def test_auto_summary_keeps_suites_separate(self):
        row=dict(status="ok",context="short",case="graph",generated_tokens=1,
                 token_ids=[1],steady_tokens_per_second=50)
        workers=[dict(suite="qsa_speed",allocator="cudaMallocAsync",result=dict(runs=[row])),
                 dict(suite="decode_optimization",allocator="cudaMallocAsync",
                      result=dict(runs=[{**row,"steady_tokens_per_second":70}]))]
        result=summarize(workers)
        self.assertEqual(len(result),2)
        self.assertEqual([r["median_steady_tokens_per_second"] for r in result],[50,70])

    def test_new_suites(self):
        for suite, count in (("qsa_precision",7),("qsa_speed",4),("decode_optimization",7),("qsa_isolation",6),("projection_ablation",6),("qsa_cache_validation",3),("mtp_baseline",5),("context_scaling",2),("mtp_pair_optimization",7),("mtp_prefill",4),("mtp_pair_kernel",2),("mtp_direct",2),("mtp_combined",4)):
            matrix=cases(suite)
            self.assertEqual(len(matrix),count)
            for _, changes in matrix:
                validate_settings(**{**BASE,**changes})
        rows=list(schedule("decode_optimization",2,42))
        self.assertEqual(len(rows),35)
        self.assertEqual([r[3] for r in rows[:7]],["warmup"]*7)
        for cold,warm in zip(rows[7::2],rows[8::2]):
            self.assertEqual(cold[:3],warm[:3])
            self.assertEqual((cold[3],warm[3]),("cold","measured"))

    def test_speculative_graph_metrics(self):
        log=("Qwen4 MTP graph admitted: variant=full static_target=True draft_graph=True\n"
             "Qwen4 compiler complete: mode=graph steps=30 "
             "{\'mixed_group\': {\'replays\': 20, \'verified\': 3}, \'mtp_draft\': {\'replays\': 15, \'verified\': 1}} skipped={}\n"
             "Qwen4 fixed speculative cache complete: pairs=12 rejected=2")
        result=metrics(log)
        self.assertEqual(result["mtp_graph_replays"],20)
        self.assertEqual(result["mtp_draft_replays"],15)
        self.assertEqual(result["mtp_target_qsa_replays"],20)
        self.assertEqual(result["mtp_fixed_transactions"],{"pairs":12,"rejected":2})

    def test_mtp_metrics(self):
        log=("Qwen4 MTP complete: 128 tokens in 16.000s (8.00 tokens/s), accepted=40/50\n"
             "Qwen4 MTP phase target_pair: calls=50 gpu_ms=3200.000 host_ms=200.000")
        m=metrics(log)
        self.assertEqual(m["decode_tokens_per_second"],8.)
        self.assertEqual(m["mtp_acceptance_rate"],.8)
        self.assertEqual(m["mtp_phase_timing"]["target_pair"]["calls"],50)

    def test_teacher_forcing_preserves_eos(self):
        import torch
        trace=[torch.tensor([2.,1.]),torch.tensor([1.,2.])]
        self.assertEqual(reference_sampling_ids([0],trace,128,{1}),[0,1])
        self.assertEqual(reference_sampling_ids([0],trace[:1],1,{1}),[0])
        with self.assertRaises(RuntimeError):
            reference_sampling_ids([0],trace,128,{2})

    def test_teacher_forced_logits(self):
        import torch
        ref=[torch.tensor([2.,1.])]*3
        cand=[torch.tensor([2.,1.]),torch.tensor([1.,2.]),torch.tensor([2.,1.])]
        result=compare_logits(ref,cand,[0,0,0],[0,0,0],teacher_forced=True)
        self.assertEqual(result["first_argmax_difference"],1)
        self.assertEqual(result["common_prefix_steps"],3)
        self.assertTrue(result["teacher_forced"])

    def test_logit_comparison_stops_at_divergence(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required")
        ref=[torch.tensor(x,dtype=torch.float32) for x in ([2,1],[2,1],[3,1])]
        candidate=[torch.tensor(x,dtype=torch.float32) for x in ([2,1],[1,2],[1,3])]
        result=compare_logits(ref,candidate,[0,0,0],[0,1,1])
        self.assertEqual(result["status"],"ok")
        self.assertEqual(result["common_prefix_steps"],2)
        self.assertEqual(result["first_argmax_difference"],1)
        self.assertEqual(result["steps"][1]["reference_top_ids"][0],0)
        self.assertEqual(result["steps"][1]["candidate_top_ids"][0],1)

    def test_metrics(self):
        log=("Qwen4 prefill: 27 tokens in 0.359s (75.20 tokens/s)\n"
             "Qwen4 decode: 512 tokens, 39.42 tokens/s; PLE host 2.87ms/forward hits=880 backing_reads=7296\n"
             "Qwen4 steady decode: 496 tokens in 11.207s (44.26 tokens/s; excludes first 16 tokens)\n"
             "Qwen4 decode complete: 512 tokens in 12.987s (39.42 tokens/s); inference total 13.347s\n"
             "Comfy model compiler graph breaks: 0, rogues: 0")
        m=metrics(log)
        self.assertEqual(m["steady_tokens_per_second"],44.26)
        self.assertEqual(m["decode_tokens_per_second"],39.42)
        self.assertEqual(m["prefill_tokens_per_second"],75.20)
        self.assertEqual(m["ple_hits"],880)
        self.assertAlmostEqual(m["ple_hit_rate"],880/8176)
        self.assertEqual(len(m["compiler_messages"]),1)

    def test_summary(self):
        row=dict(status="ok", context="short",case="graph",generated_tokens=2,
                 token_ids=[1,2],steady_tokens_per_second=40)
        workers=[dict(allocator="native",result=dict(runs=[row,{**row,"steady_tokens_per_second":44}])),
                 dict(allocator="cudaMallocAsync",result=dict(runs=[{**row,"token_ids":[1,3]}])),
                 dict(allocator="native",status="failed")]
        summary=summarize(workers)
        self.assertEqual(summary[0]["median_steady_tokens_per_second"],42)
        self.assertEqual(summary[1]["matches_native_graph"],[False])


if __name__=="__main__":
    unittest.main()
