# Qwen4 native decode performance

The native runtime retains ComfyUI/ModelPatcher/AIMDO ownership of the original
safetensors weights. It does not load a second model engine or require GGUF.
The fast path uses fixed-shape decode groups and packed W3A8 CUDA/Triton kernels.

## What's new

- Direct single-token scheduling after a reference warmup checks the model-level
  input tensors and layer ordering. Graph replay retains the existing cache/output
  parity checks. Group followers are not invoked again.
- Larger, memory-admitted graph spans can contain multiple static QSA layers.
  PLE boundaries and native weight residency checks remain mandatory.
- Single-token W3A8 gate/up+SiLU and down+weighted reduction are separately
  fused, preserving native ConvRot quantization and output rounding. Candidates
  must pass actual-bank numerical checks and demonstrate a stage-level speedup.
- Bounded event-protected host staging buffers avoid repinning every decode row
  upload. The adaptive native PLE policy retains mapped fallback after eviction
  instead of eagerly refilling the entire table on every model switch.
- MTP uses explicit verified host history for PLE and embedding lookup; rejected
  proposals are removed from that history after native cache rollback. Guarded
  DeltaNet prefill/recurrent acceleration is reused where applicable. Multimodal
  MTP remains unsupported.
- Full-token activity profiling includes sampling, PLE, decoder, and LM head.

## Suggested benchmark

Use the same checkpoint, seed, sampling parameters, input, and 512-token budget
for A/B runs. Run a warm repetition and keep the resulting prompt token count and
actual generated token count with the log. Measure text-only and image input
separately; compare alternating Krea2/Qwen4 separately from warm decode.

For the graph path, choose preallocated cache, graph decode engine, QSA graph
enabled, hyper fusion, auto grouped experts, expert page size 256, graph group
size 4, layer prefetch off, and FLA decode if available. Group size 4 now permits
a larger memory-admitted span (default maximum 8). Keep MTP off for the ordinary
decode baseline. For text-only requests, test MTP auto separately if the
checkpoint includes the head. Do not compare profile-enabled runs to regular
throughput runs.

Relevant console output:

- `Qwen4 decode DP4A graph tuning`
- `Qwen4 fused gate graph tuning` and `Qwen4 fused down graph tuning`
- `Qwen4 decode ConvRot` and `Qwen4 shared decode INT8`
- `Qwen4 steady token timing` (automatic, tokens 64–71)
- `Qwen4 direct decode input/ordering parity`
- `Qwen4 compiler complete` including direct_tokens and bypassed_wrappers
- `Qwen4 expert kernel details`, including fused_w3a8_gate/fused_w3a8_down
  for selected banks (not literal per-token dispatch counts)
- `Qwen4 steady decode`
- `Qwen4 native PLE demand-driven admission` and backing reads

A missing or rejected fused selection is a valid outcome: the verified baseline
is retained. Graph headroom is a heuristic, not a VRAM guarantee. If a native
capture fails after state mutation the request must abort; the runtime must not
replay a partially executed token.

## A/B controls

These environment variables are read at runtime. Restart ComfyUI between A/B
runs so that compiled graphs and cached tuning decisions cannot carry over.

| Variable | Default | Alternative |
|---|---|---|
| QWEN4_DECODE_GRAPH_SPAN | 8 for maximum graph group setting | 4 for original spans; up to 16 if admitted |
| QWEN4_DIRECT_DECODE | auto | 0 to use reference model forward |
| QWEN4_FUSED_GATE | auto | 0 for separate gate/up and SwiGLU |
| QWEN4_FUSED_DOWN | auto | 0 for separate projection and reduction |
| QWEN4_PLE_ADMISSION | adaptive | eager to repopulate; lazy for demand-driven mapped backing |
| QWEN4_TRACE_FILE | unset | absolute path for optional Chrome CUDA trace export |
| QWEN4_FAST_DECODE_QUANT | auto | 0 to retain staged expert activation quantizer |
| QWEN4_SHARED_DECODE_QUANT | auto | 0 to retain separate dense sibling projections |
| QWEN4_DECODE_TIMING | auto | 0 to disable bounded steady-token event timing |

Explicit RAM embedding mode still requires full native PLE admission regardless
of the adaptive policy.

The profiler is enabled through the existing Profile decode option. It traces
a later token (normally 64), including CPU wall ranges and GPU activity. Nested
CPU ranges are inclusive, so they must not be added together. GPU timing is
reported as the union of active intervals, not a sum of overlapping kernels.

## Regression tests

From the custom node repository, using the ComfyUI Python environment:

```bash
../../.venv/bin/python -m unittest discover -s tests -p 'test_qwen4_decode_compiler.py' -v
../../.venv/bin/python -m unittest discover -s tests -p 'test_qwen4_native_host.py' -v
../../.venv/bin/python -m unittest discover -s tests -p 'test_qwen4_fused_experts.py' -v
```

The final command requires NVIDIA CUDA and Triton. It exercises synthetic
canonical INT3 weights directly; runtime guards additionally check actual model
banks. A CPU-only CI pass cannot validate GPU code generation or performance.
No particular tokens/s target is guaranteed by these changes.

## Decode tuning and automatic phase accounting

The new decode DP4A and fused-stage tuner measures stateless warm-cache CUDA graph replay with native weight leases held. This excludes common activation quantization, casting and Python launch gaps from the fused-versus-separate comparison. It is still a microbenchmark: warm-cache kernel timings cannot predict a 40-layer cold-weight traversal. If optional tuning is unavailable, the verified baseline is retained. Single-launch Kitchen ConvRot is independently checked against the staged INT8 quantizer; sibling DeltaNet projections share a quantized activation only after exact parity on two inputs. The automatic steady-token timing records eight complete tokens without per-token synchronization; it reports host phase wall times and CUDA stream intervals (including waits), not GPU utilization. For an actual kernel activity breakdown, use the existing optional profiler.
