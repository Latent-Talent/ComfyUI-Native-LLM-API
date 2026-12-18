# Qwen4 native ComfyUI support — development branch

**Status: experimental native text, media, MTP and dynamic VRAM runtime implemented; real-checkpoint GPU validation pending.** All other models remain on ComfyUI's
existing loader path. No ComfyUI base files are changed.

## Intended integration

1. Stock **Load CLIP** calls `comfy.sd.load_clip`.
2. The existing `shared_clip_cache` intercepts that call once.
3. The Qwen4 dispatcher probes the safetensors **header, not tensor bytes**.
   Unknown models go straight to ComfyUI.
4. The dispatcher creates a standard
   `comfy.sd.CLIP` backed by Qwen4 PyTorch, tokenizer and ModelPatcher.
5. Stock **Generate Text**, the API, and both chat interfaces can
   reuse the CLIP model through the shared cache.

Recognized checkpoints must satisfy the native v2 runtime contract; incompatible formats fail with a clear error rather than returning a dummy CLIP.

## Inspect a checkpoint without GPU or ComfyUI imports

From the repository directory:

    python -m qwen4.checkpoint /path/to/model.safetensors

The command reads only the safetensors JSON header and an optional adjacent
`config.json`. It reports evidence, number of layers, hidden dimensions and
the available MoE, PLE, sparse, vision and MTP indicators.

For a distributed checkpoint, pass **all** shards for analysis:

    python -m qwen4.checkpoint /path/to/model-*.safetensors

The stock single `Load CLIP` node does not automatically assemble a
Hugging Face `model.safetensors.index.json`. For normal node loading, use
a consolidated ComfyUI checkpoint (such as the planned W3A8 conversion).
Multi-shard classification is provided for diagnostics and future loaders.

Embedded configuration takes priority over an adjacent config.json. Configuration is used only when `model_type` is `qwen4_moe` and
`text_config.model_type` is `qwen4_moe_text`. Filename or config alone
never triggers interception.

## Detection markers

The signature requires BOTH HyperConnection paths (attention and MLP),
a MoE router/expert weight, AND one of DeltaNet, QSA or PLE.
Qwen3.8 also has DeltaNet but lacks this combination.

Official Qwen4-35B-A3B examples:

- `model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight`
- `model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight`
- `model.language_model.layers.0.linear_attn.A_log`
- `model.language_model.layers.0.mlp.experts.gate_up_proj`
- `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight`
- `model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight`

Tensor names must be preserved through conversion for this probe.
Compressed expert `*.qweight` patterns are recognized if the distinct
HyperConnection and routing signatures remain.
W3A8 inference uses the installed ComfyUI/Comfy Kitchen native quantized operations.

## Milestones

- [x] `qwen4-dev` isolated from `main`
- [x] Inspect safetensors header without loading any tensor data
- [x] Infer model signature and safely read compatible sidecar settings
- [x] Register optional custom loader with the existing single CLIP hook
- [x] Do not intercept other architectures or disturb shared caching
- [x] Detection, sharding and loader-cache regression tests
- [x] Implement native PyTorch Qwen4 MoE, PLE, QSA, HyperConnections
- [x] Build tokenizer and token-ID-aware prefill/decode/cache
- [x] Construct a genuine ComfyUI CLIP and ModelPatcher
- [ ] Verify standard Load CLIP → Generate Text
- [ ] Test converted W3A8 checkpoints and offloading
- [x] Implement chat formatting, experimental vision and single-draft MTP
- [x] Integrate native dynamic model patching, expert paging and optional writable caches
- [ ] Validate AIMDO weight/cache paging on real CUDA hardware
- [ ] Compare numerical output to Transformers reference on real hardware

## Reference

- [Official config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
- [Official safetensors index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json)
- [Transformers Qwen4-Exp PyTorch architecture](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modular_qwen4_exp.py)
- [Transformers Qwen4-MoE model](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
- [ComfyUI native Qwen3.5 conventions](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/qwen35.py)


## Qwen4 W3A8 Converter node (experimental checkpoint format)

Add **Qwen4 W3A8 Converter** from Native LLM API / Qwen4 to an otherwise
empty workflow and queue it. No CLIP or model input is needed. The source
folder is relative to ComfyUI/models/LLM (absolute paths also accepted).
Default output is Qwen4-35B-A3B-Uncensored-W3A8.safetensors in that same LLM
folder. INT8 embeddings are enabled by default in the node; switch off for
original precision. Dry run checks headers and assets without clearing models
or writing files. The converter refuses to overwrite existing checkpoints.

The node clears the shared CLIP cache, unloads ComfyUI-managed models, runs
Python garbage collection and empties the CUDA allocator cache before
conversion. It also reports free GPU memory, progress and honors queue
interrupts at tensor/expert/chunk boundaries. It cannot forcibly free live
references in the active executor or memory allocated by other processes.
Use a standalone workflow; restart ComfyUI first if GPU memory stays occupied.

## Offline CLI

Use the original downloaded Hugging Face directory containing config.json,
model.safetensors.index.json and all referenced shards. Requires PyTorch,
safetensors and a Comfy Kitchen version supporting bits=3 in
AsymW4A8Int8Layout (0.2.42 or compatible newer build). Run using ComfyUI's
Python environment, with ComfyUI stopped to free VRAM.

From the custom node repository directory:

    ~/ComfyUI/.venv/bin/python -m qwen4.convert_w3a8 \
      ~/ComfyUI/models/LLM/Qwen4-35B-A3B-Uncensored --dry-run

    ~/ComfyUI/.venv/bin/python -m qwen4.convert_w3a8 \
      ~/ComfyUI/models/LLM/Qwen4-35B-A3B-Uncensored

Add --int8-embeddings to additionally quantize the regular token table and
sharded PLE n-gram tables (rowwise INT8, no rotation). Default keeps these
tables at original precision for the first reference conversion; INT8 lookup
requires explicit runtime integration, including any tied output weights.

The output is a single sibling file ending in -W3A8.safetensors.
The configuration, tokenizer, processor assets and quantization manifest
are embedded as raw uint8 tensors; config.json is also stored in header
metadata for header-only detection. No external sidecar is needed. The
original HF directory is untouched. The output is streamed into a temporary
sibling directory and published only after validation; interrupted conversions
resume from the last committed journal. Ensure sufficient disk
space for the output (potentially large because embeddings, vision and MTP
are preserved). No additional complete payload is written.

### Mixed-precision policy (v2)

Main routed experts use W3A8 ConvRot with W4A8 / INT8 / original per-expert
fallback. Main attention, eligible DeltaNet and shared-expert linears use
INT8 ConvRot. PLE and token embeddings use optional rowwise INT8 (enabled
in the node). Vision, MTP, HyperConnections, sparse indexer, routers and
recurrent buffers remain original by default. Optional mtp_w4a8 (CLI
--mtp-w4a8) quantizes only MTP expert banks (W4A8 / INT8 / original).
The W3A8 threshold is configurable (20% default); W4A8 is capped at 10%,
INT8 at 2%. These are reconstruction checks, not inference quality metrics.

Before writing a real checkpoint, the node requires the installed ComfyUI
MoEExperts loader to round-trip synthetic W3A8, W4A8 and INT8 expert banks.
It stops before creating the output if any native packing or reconstruction
check fails. CLI callers can opt in with --require-native and a ComfyUI
PYTHONPATH. This tests local kernel/loader compatibility, not model quality.

The dry run estimates the weight payload before fallback. The converter
checks free disk space against that estimate. Actual size also includes
higher-precision outliers, assets and headers. Resume is automatic on the same
output filename with unchanged settings. The hidden .<filename>.partial folder
stores the streamed payload and durable JSON journal. Completed expert banks
and embedding tables are committed individually; other tensors every 16 records.
The current unfinished tensor/batch is redone. A changed source, settings,
backend version or converter code requires explicit restart_partial (CLI
--restart-partial). The final file is checksum-verified byte by byte before
publication; this adds a sequential disk read. A tiny hidden destination lock
file remains to prevent concurrent writers. Original model files are untouched.

The source tokenizer may use tiktoken.model rather than tokenizer.json; both
are accepted. Python tokenizer/processor source is preserved as inert bytes,
never imported or executed by conversion. The source model index is authoritative;
unindexed auxiliary safetensors (such as edit.safetensors) are not model weights.

### Native loader contract

Version 2 follows ComfyUI MoEExperts state-dict layout: weight, weight_s_rel,
weight_s_channel, weight_codebook (one table per bank), comfy_quant
(including num_experts), or INT8 weight / weight_scale. The shared codebook
is selected from representative sampled rows, then reused for each expert
with Comfy Kitchen's codebook_tensor argument. Expert rows and scales keep
their expert dimension. Mixed precision banks have separate
.qwen4_groups.<precision> prefixes. The manifest maps every original bank
to its sub-bank prefixes and expert_indices, original shape/dtype and
reconstruction errors. qwen4.bundle.expert_group_state_dict exposes native
group keys. The runtime maps routing IDs to group/local indices.
Version 1 manifests remain readable but their stacked per-expert codebooks
are not a native bank layout.

Non-expert tensors retain original names. Use qwen4.bundle.read_asset
for tokenizer/processor files. Filter reserved __qwen4_bundle__. tensors
before parameter loading. The HF config is architectural metadata, not a
Transformers-compatible quantization declaration.

References:
- https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ops.py (MoEExperts)
- https://github.com/Comfy-Org/comfy-kitchen/blob/main/comfy_kitchen/tensor/w4a8_int8.py
- https://github.com/Comfy-Org/comfy-model-tools/blob/main/quant_int8_convrot.py

Vision and MTP are preserved by default and used by the experimental runtime; full-checkpoint GPU validation remains necessary.


## Low-VRAM conversion and runtime foundations

New nodes default to int8_embeddings=true, mtp_w4a8=true and
int8_output_head=true. Existing workflow values are not forcibly changed;
missing optional arguments preserve the earlier behavior. CLI opts into these
with --int8-embeddings --mtp-w4a8 --int8-output-head. Only an explicitly
untied, eligible language-model head is quantized (INT8 ConvRot); its output
rows are processed in bounded chunks. A failed INT8 error check preserves
the original head. All vision and non-expert MTP weights remain original.
For a quality-first comparison disable MTP/output-head quantization.

Dry run reports a proposed 18 GiB GPU weight budget and separate estimates
for CPU PLE/token tables, core text weights, MTP and on-demand vision. Actual
packed weight byte counts after fallbacks are recorded in memory_plan in the
embedded manifest. These are weight-only estimates, not actual GPU allocations
or a guarantee of fit: cache, scratch, allocator and unrelated GPU usage are
not included.

qwen4.memory.CPUEmbeddingTable provides CPU/mmap-backed original or rowwise
INT8 embedding lookup, dequantizing and transferring only selected rows in
bounded chunks. ShardedCPUEmbedding routes contiguous global IDs to explicit
ordered shards. They are deliberately not nn.Modules so model.to(cuda) cannot
implicitly move their tables. The actual Qwen4 n-gram hashing and ID layout
must come from the native architecture, not be inferred from shard filenames.
These building blocks are used by the native runtime. Vision lazy loading, packed-expert paging and optional native writable caches are implemented. INT8 KV quantization remains separate future work. No VRAM reduction or speedup is claimed until measured on real hardware.


## Conversion throughput

Expert quantization uses bounded batches of row-independent matrices with a
single native codebook per bank. The converter transfers a batch once,
checks relative L2 reconstruction per expert, and retries only rejected
experts at the next precision. Batch size adapts to free CUDA memory,
matrix dimensions and max_experts_per_batch (16 default, CLI --max-experts).
CUDA allocation failures halve the batch and retry before committing output.
A small backend preflight compares exact packed bytes/scales with the
single-expert path; if it fails, batching is disabled. Real-checkpoint
performance still requires measurement.

Embedding and output-head chunks use FP32 device reductions with double
precision host accumulation and preallocated CPU output. Expert components
are streamed as slices rather than stacked into another bank-sized tensor.
The Kitchen Hadamard helper already caches matrices. Conversion reports
experts/sec and elapsed time by operation, plus checksum readback time.
SHA-256 integrity, resume journal and precision fallbacks remain enabled.
No asynchronous transfer pipeline or new kernels are introduced.
Previous partial checkpoints require restart_partial because the converter
code changed; disable that option again after the new run starts if you
want subsequent interruptions to resume.


## Experimental native generation

The v2 checkpoint loads through stock CLIPLoader into an actual ComfyUI
CLIP/ModelPatcher. Official Transformers Qwen4-MoE PyTorch classes provide
HyperConnections, QSA, DeltaNet, PLE hashing and DynamicCache. ComfyUI
mixed_precision_ops handles linears and MoEExperts with original-ID routing.
CPU token/PLE tables transfer only selected rows. There is no separate
inference service, remote Python execution or modification of ComfyUI core.

Text and image/video input are supported experimentally. Empty media sockets
are ignored; unsupported audio is rejected explicitly. Diffusion conditioning
and persistent ModelState continuation remain unsupported. Token streaming
uses the installed ComfyUI reporter where available and otherwise returns
the final text without incremental preview. Existing v2 checkpoints do not
require reconversion.

## Native dynamic VRAM management

### Workflow-level configuration

### Optimized inference backends

The experimental native grouped path consumes the existing converter's
canonical W3A8 / asymmetric W4A8 / compatible rowwise ConvRot INT8 weights.
It shares native Kitchen activation quantization across routed experts,
uses GPU scheduling and grouped GEMM for prefill, and grouped GEMV for
small decode batches. It does not expand all experts to BF16 or require
checkpoint conversion. The reference fallback uses one native bank lease
per active projection rather than repeated casts of the same bank.

The first grouped call for each bank and shape class compares against
the native Kitchen expert operation. A numerical or compiler compatibility
failure disables that grouped path for the layer. Fatal CUDA errors are
not hidden. First-run compilation and numerical checks can be expensive;
compare warm runs as well as cold runs.

Recommended initial benchmark on a 24 GB RTX 4090 with the 15.78 GiB
language weights: dynamic VRAM, resident cache, expert page size 256,
MTP off, prefill chunk 512, profile off, expert execution auto, PLE auto,
QSA eager, layer prefetch off, hyper fusion off. Use the same prompt and
128-token limit. Compare against expert execution staged, then reference;
compare full versus dynamic with the same optimized backend.

Additional workflow settings:

- expert_execution: auto (grouped kernels with staged fallback), staged
  (one bank lease per projection), reference (old expert loop).
- ple_convolution: auto (guarded dilated Triton kernel), torch, reference.
- cache_mode: resident (reference growing GPU cache), preallocated (fixed
  GPU K/V storage with logical length and rollback), paged (experimental
  native writable AIMDO).
- qsa_attention: eager, sdpa (dense selected mask), sparse (selected-KV
  gather for long contexts and small decode batches).
- layer_prefetch: opt-in scoped native resident-layer pinning, not
  asynchronous cross-layer lookahead.
- hyper_fusion: opt-in fused HyperConnection mixing and reinjection.
- mtp_override: node, off, auto (performance-tuned for requests of at
  least 96 tokens), 2 (forced one-draft verification). Auto measures
  ordinary target decode and speculative decode, retaining the target
  cache and switching to ordinary decoding if slower.

The runtime reports actual grouped/staged/reference layer dispatch counts,
prefill/decode speed, cache storage, and MTP target/draft prefill times.
The new kernels are experimental until CUDA tests pass. CPU CI exercises
routing, reference parity, cache rollback, sparse selection and fallback
math but does not certify RTX 4090 speed or AIMDO kernel behavior. Run the
optional CUDA tests in the installed ComfyUI Python environment:

```bash
cd ~/ComfyUI/custom_nodes/ComfyUI-Native-LLM-API
../../.venv/bin/python -m unittest discover -s tests -p 'test_qwen4_optimization.py' -v
```

Whole-model CUDA graph capture is deliberately not enabled: reference
DynamicCache, CPU embedding lookups, variable-length generation and
AIMDO VBAR lifetimes require a separately validated graph-safe state
and allocation design. Scoped layer pinning is not a claim of graph
support.


The ordinary ComfyUI **CLIPLoader** now selects the optimized profile for
recognized converted Qwen4 v2 checkpoints in native dynamic VRAM mode.
No ComfyUI core changes or checkpoint reconversion are needed. The profile
matches fast_pair_ple, the configuration that measured 109.54 verified
steady tokens/s on the RTX 4090: preallocated KV,
whole expert banks, 1024-token pipelined prefill, shared INT8 projections,
FLA, robust kernel tuning and graph decode.

Automatic MTP selects 2_graph_ple_stage for text and image/video requests with dynamic
CUDA (native or cudaMallocAsync allocator), an MTP head, FLA and at least
128 requested output tokens. No allocator launch flag is required. The
OpenAI-compatible API uses this same stock CLIPLoader and generation
policy; MTP auto or 2 in stock Generate Text selects the same guarded optimized pair path. The separate experimental Qwen4 CLIP Loader retains explicit legacy modes. Sampled and penalized
requests use the same pair verification path with their requested target
sampler, not the greedy-only batched head shortcut. Their throughput and
exact sequence parity have not been measured by the 109.54 t/s test.
Profiling, short requests and missing dependencies retain ordinary
decoding. Image/video requests encode vision once before admitting the MTP
head. Target prefill uses the same vision embeddings and M-RoPE positions
as ordinary generation; the draft uses shifted vision-conditioned embeddings
and target residual positions, including across prefill chunks. Generated
positions use the same continuation delta while rollback uses physical token
counts. Multi-token block modes fall back to pair staging for media. No audio
support is added. Multimodal MTP is experimental pending real-checkpoint GPU
parity, acceptance and throughput tests. Async allocation uses the existing allocator-aware eager-event
kernel tuning and guarded graph capture, without switching the global
allocator. The exact PLE-staging speed and parity on cudaMallocAsync
still need GPU validation; the speed record used the native allocator.
Explicit experimental MTP choices are respected. Qwen4 API streaming directly reports committed token IDs to the request-local session, even on ComfyUI builds without native token-preview hooks. CUDA graph execution and speculative verification are unchanged. CPU/full loaders
and explicit legacy cache/page/profile environment overrides retain their
compatible settings. Stock CLIPLoader now uses lazy mapped PLE admission to avoid a blocking 20 GiB host copy before the first token; the existing decoded-row cache remains active. Explicit Qwen4 CLIP Loader auto or RAM mode retains eager admission for controlled comparisons. Cold mmap faults may move cost into prefill or decode; measure both cold and warm requests. Logs include CLIP construction, weight/host admission, runtime first token, and API registration-to-worker/first-token/first-SSE-text/total latency (excluding pre-registration image resolution). The record used automatic host PLE admission and a
warm 55-token prompt, greedy generation and a 128-token output budget;
it is not a guaranteed end-to-end rate or a sampled API benchmark.

Use **Qwen4 CLIP Loader** under Native LLM API / Qwen4 for explicit
workflow-local settings and experimental modes. It returns a normal CLIP
connection and retains existing user-selected settings.

For controlled benchmarks use the same prompt, seed, sampler and 128-token
limit, with profiling off, resident cache, and prefill chunk size 256:

| Test | VRAM | MTP override | Expert page |
| --- | --- | --- | --- |
| A | full | off | ignored |
| B | full | 2 | ignored |
| C | dynamic | off | 16 |
| D | dynamic | 2 | 16 |
| E | dynamic | off | 64 |
| F | dynamic | off | 256 |

MTP override "node" follows Generate Text, "off" disables it, "auto" measures speed, and "2"
requests one draft token. Profile decode is a separate diagnostic that
disables MTP. The paged cache is experimental; test it separately after
the resident-cache comparisons. Changing loader settings rebuilds the CLIP
rather than reusing the stock shared-cache entry, so compare inference logs,
not cold load time. Keep only one benchmark loader active at a time.


Default `QWEN4_VRAM_MODE=auto` selects the dynamic CoreModelPatcher when
CUDA, active AIMDO and cast-aware native MoEExperts are available; otherwise
it selects full residency. Explicit dynamic mode fails clearly if those
capabilities are missing. Start ComfyUI with the following environment
variables (stop the previous instance first):

```bash
cd ~/ComfyUI
QWEN4_VRAM_MODE=dynamic QWEN4_CACHE_MODE=resident .venv/bin/python main.py
```

- Dynamic weights use native cast/prefetch/VBAR machinery. Experts are
  divided at load time into pages of 16 experts by default, retaining the
  original checkpoint's codebooks and expert IDs. Set
  `QWEN4_EXPERT_PAGE_SIZE=8` or another value from 1 to 256 to experiment
  with transfer granularity; this is not a conversion option.
- RMSNorm and router modules use native weight casting. Direct-access
  convolution kernels, recurrent coefficients and buffers stay resident
  rather than being unsafely offloaded.
- CPU embeddings remain outside the pageable GPU model. The patcher reports
  logical host backing bytes separately from GPU model size. Mapped bytes
  are not a measurement of physical RAM residency.
- Vision and MTP have independent ModelPatchers, loaded on demand and
  released through ComfyUI memory management.
- Kijai MemoryVisualization identifies the registered model classes as
  Qwen4TextEncoder, Qwen4CLIPVisionEncoder and Qwen4MTPTextEncoder.
  Native VBAR residency is available for the dynamic patchers.

The default resident cache keeps the reference DynamicCache and reserves
memory for the requested context, recurrent state and MTP rollback. To test
native writable AIMDO allocation for the large indexed-attention K/V and
DeltaNet recurrent matrices, use:

```bash
cd ~/ComfyUI
QWEN4_VRAM_MODE=dynamic QWEN4_CACHE_MODE=paged .venv/bin/python main.py
```

The paged cache is experimental and request-scoped. QSA compressed indices,
PLE convolution and token context, counters and small rollback history remain
ordinary execution-device tensors. Kijai deliberately excludes writable
cache models from its individual model list; their allocations contribute to
overall VRAM and Qwen4 logs report cache capacity and residency. No saved
conversation state or cross-request cache continuation is introduced.

Full-residency fallback:

```bash
cd ~/ComfyUI
QWEN4_VRAM_MODE=full QWEN4_CACHE_MODE=resident .venv/bin/python main.py
```

CPU CI tests cover expert page routing, accounting, native loading policy,
reference numerical parity, incremental cache updates and rejected-token
rollback using a CPU backing for the paged-cache adapter. They do not execute
CUDA kernels or actual AIMDO paging. Test identical seeded prompts in full and
dynamic modes, then try paged caching separately; compare generated tokens,
prefill and decode timing, and VRAM. Dynamic paging can reduce pressure but
may be slower if weights are repeatedly transferred.

## Experimental MTP decoding

Select **auto** in Generate Text or in the CLIP-based OpenAI API to use
the stock loader's optimized pair verification policy. **2** requests the
legacy pair implementation and **off** retains ordinary decoding. Both text
and image/video prompts can use pair MTP. Multimodal MTP preserves the
vision-conditioned prompt embeddings and rotary position mapping; block
speculation requests with media select pair staging instead. Profiling
disables MTP. Invalid MTP prompt geometry or failed draft admission falls
back before the first target token is processed.

The draft layer loads its preserved or packed weights from the existing v2
checkpoint on demand, shares the target's embeddings and output head, and is
released after generation. It consumes the original pre-mixer residual
streams. The draft proposes its argmax; only the main model's selected token
is emitted. The main model checks both tokens in one forward, and its
rollback-capable DynamicCache removes the rejected suffix including recurrent
and QSA/PLE state. Sampling is still performed with the target sampler, not
with draft logits. Batched verification may introduce numerical differences
relative to one-token execution. The deterministic proposal policy is a
correctness-first starting point rather than optimal sampled acceptance.

The runtime logs accepted/proposed tokens, acceptance percentage and decode
throughput. If the head cannot be loaded or free VRAM is insufficient it logs
the reason and falls back before generation starts. No checkpoint conversion
is required if the existing v2 file contains MTP weights. GPU inference,
acceptance and throughput remain unverified; compare the same prompt using
off versus 2 before relying on speculative decoding.


### Diagnosing slow host PLE lookup

The PLE tables are not GPU weights. `ple_batch_lookup=true` hashes the prompt
on the host and uploads only the selected rows. Sorted, deduplicated gathers
and a bounded decoded-row cache reduce redundant checkpoint-backed reads.
The cache is per sharded table, bounded by 32 MiB and 32768 rows; it does not
change the checkpoint's precision.

`host_embedding_mode` controls the backing:
- `auto`: dynamic AIMDO models use native, unregistered HostBuffer blocks
  (up to approximately 256 MiB each). Native model admission precedes
  population. The loader requests host memory, commits only blocks that
  fit the current budget and retains any partial residency. Released
  blocks are restored on later generation requests.
- `mapped`: retain original file-backed storage and the hot-row cache.
- `ram`: require all host embedding blocks to be admitted. It is neither
  CUDA-pinned memory nor a guarantee against OS swapping. Insufficient
  budget raises an explicit error rather than overcommitting RAM.

If the installed ComfyUI/AIMDO lacks native file-slice or unregistered
HostBuffer support, the previous anonymous-RAM admission path remains
available. A native block fill increases cold-load time; benchmark that
separately from warm prefill. No checkpoint reconversion is required.

Prefill logs include requested and unique rows, cache hits, actual backing
reads, process major/minor page faults, storage read bytes, and swap changes
where supported. Process-wide counters are approximate attribution (other
threads can contribute). A backing read is a logical row gather, not
necessarily a physical storage read. Decode logs include average CPU PLE
preparation time. These measurements distinguish host paging from GPU
compute and do not require environment settings.


### Reusing the loaded encoder during benchmarking

The dedicated loader now separates model construction settings from request
settings. Changing profile_decode, profile_prefill, cache_mode,
prefill_chunk_size, or mtp_override reuses the clean cached CLIP and applies
those options only inside the generation lock. Changing model construction
options (including expert paging, device residency and installed optimization
hooks) may still rebuild the encoder. Native PLE blocks belong to the
shared runtime, so ordinary CLIP clones do not duplicate them. Independently
rebuilt runtimes have independent native storage. The legacy anonymous
fallback still shares immutable copies by exact checkpoint identity.
Explicit mapped backing does not create resident blocks.


### Native graph-based decoding (experimental)

The CUDA activity trace on the 4090 showed 5,587 GPU activities, about
14 ms of GPU-active time over a 214 ms instrumented timeline, and 5,693
cudaMallocAsync/cudaFreeAsync pairs per token. This motivated graph-based
execution rather than another rewrite of the W3A8 dot products.

The workflow-local `decode_engine` setting offers:

- `eager` (default): ordinary reference-based execution with all existing
  W3A8 kernels and the new persistent sampling/token buffers.
- `allocations`: native allocation recording and reuse for fixed-shape
  segments, without CUDA graph capture.
- `graph`: native allocation recording plus CUDA graph capture/replay of
  initialized recurrent layers without PLE and stateless MLP tails.
  Native VBAR block signatures are checked before replay. The first
  capture and first subsequent replay are compared to eager execution
  (including the recurrent cache and exact token count). Failed parity
  disables the segment. Capture errors abort the request rather than
  re-executing a partly advanced cache.

Requires native dynamic CUDA VRAM, preallocated cache, expert page size
256, expert_execution=auto, hyper_fusion=true, layer_prefetch=false and
compatible ComfyUI/AIMDO/Kitchen graph APIs. Unsupported configurations
log the reason and use eager execution. MTP still uses its separate
ordinary speculative path; set mtp_override=off for this benchmark.
Prefill, growing QSA attention, CPU embeddings and sampling remain
outside the captured scopes. Only request-owned buffers and fixed state
addresses enter the capture. Graphs are destroyed before the request's
cache is released, and are not reused across prompts.

The first two tokens warm the optional kernels. Subsequent calls may
compile graphs and run two parity checks. Test with 256 generated tokens,
identical prompt/seed and profile_decode=false. Change only decode_engine
between eager, allocations and graph: these settings reuse the loaded
CLIP model. Compare `Qwen4 steady decode` (excludes first 16 tokens) and
`Qwen4 decode complete` (all tokens); the latter includes compilation
and validation, but graph teardown is additionally included in the
outer ComfyUI prompt time. For graph mode, `Qwen4 compiler complete`
reports captures, replays, verified segments and skip reasons. The
synchronous module profiler is bypassed in compiled mode; the activity
trace is still available as an opt-in diagnostic and may perturb timing.

CPU regression tests cover recorder ownership/control flow, simulated
capture/replay, parity failure rollback, and persistent seeded sampling.
Actual AIMDO/CUDA graph capture, memory use, numerical parity and speed
must be verified on a compatible GPU installation. No throughput target
is guaranteed.


### Fresh-prompt prefill performance

All ordinary requests start with a fresh model cache. Repeated prompts can
still be faster because the decoded PLE row cache, weights and kernel code
are warm. Do not compare cold checkpoint load or vision encoding against
llama-bench prompt processing.

Request-local controls (no weight reload):
- `prefill_gemm=baseline`: existing grouped packed GEMM tile (16,32,64).
- `prefill_gemm=tuned`: test several output/K tile sizes using CUDA events
  on actual whole-bank routed activations, after compilation warmup. Require
  exact output parity against the baseline and a measured improvement of
  at least 5% before retaining a candidate. Selection is cached by device,
  projection geometry, quantization layout and batch-length bucket.
  First tuning runs include extra compilation/validation time; use subsequent
  runs to compare throughput. Multi-page banks keep the baseline.
- `prefill_row_cache=bypass`: read unique requested PLE rows from the backing
  for each prefill chunk, without consulting or populating the decoded-row
  cache. Deduplication inside a chunk still applies. The ordinary decode row
  cache is unaffected. This is not disk-cache eviction or a claim that a
  repeated prompt is fresh at the operating-system level.
- `prefill_pipeline=true`: one CPU-only chunk of PLE lookahead while the GPU
  processes the current chunk. Only enabled with RAM backing and CUDA,
  disabled when profiling. The worker is joined before leaving prefill.
  Compare exposed host wait rather than adding overlapped CPU work to GPU time.

The CPU embedding path now gathers BF16 scales as raw uint16 and converts
finite FP32 selected-row products to BF16 with round-to-nearest-even,
without launching PyTorch CPU conversion threads for each shard. Text
prefill also avoids transferring token IDs back from GPU for host embeddings.

Benchmark text-only prompts, approximately 1,500-2,000 tokens, identical
context and seed, MTP off, 1 generated token, no profiling. Keep model
weights and host tables resident. Compare baseline vs tuned at chunk size
512 and 1024, then pipeline on/off. Use cache bypass for controlled A/B and
several different real prompts to confirm generalization. Logs show actual
row hits/backing reads, exposed host wait, and selected GEMM tile timings.
With `profile_prefill=true`, the second chunk gets a CPU/CUDA timeline trace
without per-module synchronization. Profiling and tile tuning runs are not
throughput measurements. Actual GPU performance, numerical parity of new
tile variants, and peak scratch VRAM require validation on the target GPU.


### Additional prefill acceleration

Two independent, workflow-local experimental options:

- `prefill_shared_quant=true`: reuse one native ConvRot INT8 activation
  across compatible sibling projections (DeltaNet input projections,
  QSA query/key/value/index projections, HyperConnection input/injection,
  and shared expert gate/up). Uses native Kitchen CUTLASS on canonical
  per-channel INT8 weights, inside ordinary Comfy cast leases. No weight
  concatenation or permanent device weight storage. Exact output parity
  is checked against each original projection before accepting it.
  Unsupported, patched, or incompatible projections remain on the
  native path. Requires the installed Kitchen version to expose its
  prequantized CUTLASS and fused quantizer interfaces.

- `prefill_deltanet=fla`: optional Flash Linear Attention chunk recurrence
  for ordinary unmasked prefill. It preserves the pinned Qwen4
  convolution, projections, gate calculation and cache update. Compare
  attention output and FP32 recurrent state against the pinned reference
  for initial and continued chunks, per layer. Reject a kernel on parity
  failure and continue with the reference recurrence without advancing
  the cache twice. Decode and MTP are not intercepted.

Install only the optional FLA kernel package, if not already installed,
without replacing the existing ComfyUI PyTorch/Triton environment:

```bash
cd ~/ComfyUI
.venv/bin/python -m pip show fla-core
# If missing, inspect the install plan before proceeding:
.venv/bin/python -m pip install --dry-run 'fla-core==0.6.1'
.venv/bin/python -m pip install --no-deps 'fla-core==0.6.1'
.venv/bin/python -c 'from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print("FLA import OK")'
```

FLA is optional; no dependency installation is performed by the node.
If imports or parity fail, retain the reference path. Check dependency
compatibility before installing anything else.

Benchmark a resident model with fresh text prompts, row cache bypass,
no profiling, one generated token, MTP off. Compare each option
independently with the same prompt and seed, after the initial
compilation/validation pass. The counters in `Qwen4 prefill shared
quantization` and `Qwen4 prefill DeltaNet` prove dispatch or fallback;
the settings alone do not. CPU CI checks control flow and reference
math; actual CUDA numerical parity and throughput remain GPU tests.


### Native multimodal residency

Dynamic Qwen4 requests now retain a single lazy vision patcher per text
runtime/device and admit both patchers together via native model management.
The vision patcher is marked inactive after encoding; AIMDO may evict it
as needed. Do not force a cache flush or reload the text patcher after
every vision forward. Full residency keeps the sequential load/offload
policy. This is not an image-feature cache; different images and repeated
images still execute the vision tower. The vision residency log reports
text/vision loaded bytes before and after admission, so actual retention
can be verified. The extra vision weights remain subject to normal native
memory management. GPU retention and throughput require runtime validation.


### Multi-layer decode CUDA graphs

The dedicated Qwen4 loader defaults to `decode_graph_group_size=4` and `decode_qsa_graph=true`.
Use 1 for the previous per-layer execution or 2–4 to test larger
consecutive recurrent segments. With static QSA graph mode enabled, mixed
groups may include one indexed-attention layer. PLE remains a hard boundary. Native Comfy checks every VBAR block signature before
replaying a multi-layer graph. Initial capture and first replay are
compared to ordinary execution, including all recurrent states.
Output recording and layer hooks disable grouping. The group size
is reduced at admission if native available memory is below a
conservative 512 MiB per additional layer heuristic. This does not
reserve VRAM or guarantee memory availability throughout capture.

`Qwen4 compiler VRAM` reports physical CUDA free/total, PyTorch
allocated/reserved, native available memory and selected group limit.
AIMDO storage is not necessarily represented in PyTorch's allocated
counter. `Qwen4 compiler complete` reports grouped segment counts,
covered layers, validated captures and replays.

Compare group sizes 1 and 3 with the same resident model, prompt,
seed, maximum length and profiling disabled. Use steady decode
(excludes the first 16 tokens) and report compiler diagnostics.
Set profile_decode=true only for a separate CUDA trace if needed.
When static QSA graphs are disabled, indexed attention remains outside
graph capture. Persistent graphs across requests and MTP are not enabled
by this change.


### Native memory admission

Before allocating CPU embedding tables, the loader asks ComfyUI
to release inactive workflow outputs to the required available-RAM target,
then requests native pin reclamation for any remaining shortfall. It
rechecks measured available memory (including the cgroup limit) before
copying; reported reclaimed bytes do not establish actual availability.
A 512 MiB reclaim margin and bounded retries handle delayed decommit.
Explicit mapped mode and already fully resident tables do not trigger
host admission reclamation. The high-RAM setting and native pin pressure policy
are respected, and active output eviction is not requested.

Before native dynamic GPU admission, Qwen4 requests bounded reclamation
from other dynamic models not in the current prompt. The requested model
and its clones/dependencies are protected. The target covers remaining
model weights plus scratch and native reserve when the complete working
set fits on the device, otherwise scratch only. Actual model loading,
paging and placement still belong to ComfyUI. This is not a force-full-load
operation. Other processes, current-prompt allocations, and non-reclaimable
memory can prevent the target from being reached.

Look for `Qwen4 native RAM admission`, `Qwen4 native RAM admission result`,
and `Qwen4 native VRAM admission` when there is a shortfall.

### Native AIMDO checkpoint and reclaimable PLE storage

The dynamic text, vision and MTP weight readers now call native
`comfy.utils.load_torch_file` with metadata, retaining file-slice backing
where tensors are not converted or transformed by the native weight loader.
Ordinary CPU/full-mode loading retains the safetensors reader.

The native embedding store owns unregistered HostBuffer blocks and uses
direct native file-slice reads for their original weights and scales.
Selected-row lookup retains the existing numerical behavior, decoded-row
cache and CPU dequantization. Uncommitted blocks use original mapped
rows, so partial admission does not invalidate the model. The active
generation and row gather locks prevent release while a read is in flight.

Per-instance ModelPatcher RAM accounting reports committed native block
bytes; native `partially_unload_ram` frees blocks when the regular
weights tier is eligible and native pins have not met the request.
Full native unpatch releases those blocks, whereas clone detachment
preserves the shared runtime. No core ComfyUI classes or global pin
stacks are modified. Reclamation is block-granular, with reverse
population order, not an adaptive hot-block cache.

Look for:
- `Qwen4 checkpoint reader: native ComfyUI AIMDO mmap`
- `Qwen4 native PLE storage`: block count and capacity.
- `Qwen4 native PLE admission`: bytes populated and committed.
- `Qwen4 native PLE eviction`: bytes released under native memory pressure.

Prefill lookahead is enabled for fully resident native storage, just as
for anonymous RAM. If native PLE is partially resident, the loader logs
`native_partial`; if no blocks fit it logs `native_mapped`. Legacy
mapped auto-mode instances are retried after native GPU admission.

Validate with a warm Qwen4 request, then a Krea2 workflow under host RAM
pressure, then Qwen4 again without restarting. Check resident block
accounting, row parity, system available RAM, swap and throughput. Native
file transfer and decommit behavior must be verified on the installed
AIMDO version; CPU mock tests cannot establish hardware performance.


### Mixed-layer graphs and direct indexed QSA decode

With `decode_engine=graph`, `cache_mode=preallocated`, `qsa_attention=sdpa`,
`decode_qsa_graph=true`, the compiler now partitions consecutive decoder
layers into fixed-shape groups of up to `decode_graph_group_size` layers,
including at most one static indexed-attention layer per group. PLE,
uninitialized state, output recording, hooks, nonresident/transformed
weights and incompatible cache shapes remain capture boundaries.
Each mixed graph uses explicit rotary and compression-mask inputs and
validates both output and every included cache state on initial capture
and first replay. A failed parity check disables that group. Memory
headroom still limits the admitted group size.

For single-token static QSA, a Triton split-K indexed GQA implementation
reads the original K/V cache at selected positions and merges partial
softmax results. It avoids building the dense attention mask, repeating
KV heads and materializing a gathered KV cache. The upstream indexer
and its compression updates are unchanged. During ordinary warmup each
layer is compared to upstream SDPA; the optimized kernel is retained only
if numerical parity passes and its measured attention time is at least
5% lower. Unsupported or slower geometries retain SDPA. No calibration
or host index readback is performed during graph capture/replay.

Benchmark with profiling disabled and an identical prompt/seed/max length.
Use group size 3, then 4. Look for `Qwen4 compiler mixed groups`,
`Qwen4 indexed QSA layer=...` and `mixed_group` in compiler completion.
The CUDA-only kernel parity/replay test can be run from the ComfyUI venv
with `python -m unittest discover -s tests -p test_qwen4_indexed_decode.py -v`
while in the extension directory. CPU CI does not validate CUDA execution
or establish a throughput gain.


### Fused DeltaNet decode

The dedicated loader now defaults to `decode_deltanet=fla`. Single-token
ordinary recurrence uses FLA's fused recurrent gated delta rule instead
of the fragmented reference PyTorch recurrence. Projections, causal
convolution, gates, cache updates and output normalization are unchanged.
Each layer checks both output and FP32 recurrent-state parity independently
from the prefill checks; failed or unavailable kernels retain the
reference path. The first ordinary decode steps perform validation before
native graph capture. Packed/masked inputs and MTP rollback remain on
the reference implementation. Set `decode_deltanet=reference` for a
controlled comparison. Look for `Qwen4 decode DeltaNet` in request
completion; Python dispatch counters do not include graph replays.


## MiniMax H3 — published Qwen4 v5 Plato's Key (experimental)

Use native **Load CLIP** or **Qwen4 CLIP Loader** → **Qwen4 H3 Patch CLIP**
→ existing H3 conditioning nodes. Do not apply the external H3 patch node a
second time. Keep an unpatched branch of the original CLIP for Generate Text.
The H3 patch uses a clone and scopes the bundled TE-LoRA to conditioning only.

Download the published text-only v5 key from
https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/Qwen4/minimax_h3_32b_pk_lora_qwen4_35b_a3b_w4a8.safetensors
into `models/clip_projections/`. For default token-0 sink injection, install
ComfyUI-H3-Text-Encoders or copy its `keys/h3_qwen32b_token0_sink.safetensors`
into that same directory. Start with both strengths 1.0. No second encoder
or Qwen3-VL-32B weights are needed; a local Qwen target tokenizer is required.

The v5 key was calibrated on W4A8 GPTQ, not the native W3A8 Uncensored
conversion. Output quality, exact numerical parity and GPU performance
remain to be measured. Text-only conditioning leaves H3 reference imagery
to its VAE; no Qwen4 vision projection is applied. The adapter rejects
missing/bypassed LoRA modules instead of silently producing unadapted
conditioning. Scheduled CLIP hooks are not supported. CPU projection is
float32 and tiled to bound scratch use.


### H3 short-prompt latency policy

For up to 512 donor tokens, the H3 adapter uses cached expert GEMM tiles
(or the verified baseline), native projections for cold/unverified shared
INT8 modules, and bounded FLA parity checks: one full check per geometry
then per-layer 64-token causal-prefix and probe-state validation. Sampled
checks do not certify the full continuation state and never mark the
ordinary LLM generation validation flags. Failed checks fall back to the
full reference. Longer H3 prompts and ordinary text generation keep their
existing full validation policy. This is a latency/validation tradeoff
pending real-checkpoint numerical and video-quality evaluation.

Ten taps now remain on the execution device until a single stacked CPU
transfer per chunk; LoRA factors are packed and uploaded together per
device/dtype, scoped to each request. Logs break out PLE host I/O/wait,
forward CUDA interval (including submission gaps), capture synchronization,
kernel validation statistics, LoRA staging and CPU projection. No persistent
extra GPU weights, no allocator flags.


### Sparse H3 PLE cold reads

On Linux/WSL, native mapped H3 conditioning opens a separate read-only
checkpoint descriptor with random-access advice. It uses bounded, coalesced
positional reads of the selected embedding rows (up to eight I/O workers),
rather than faulting through the large AIMDO mmap. Resident blocks and the
existing decoded-row cache take priority; the exact row dequantization
routine is unchanged. The descriptor is scoped to the conditioning request
and checked against the loaded checkpoint's file identity. Unsupported
platforms retain native mmap. No environment or launch options needed.
The diagnostics report sparse logical payload, requested bytes, spans,
and process-wide forward I/O separately (lookahead can overlap forward I/O
for multi-chunk prompts).


### Automatic CUDA PK projection

Only H3 conditioning invokes the PK matrix. Normal text generation and
MTP do not execute it. The adapter uses full or tiled FP32 CUDA GEMM when
physical free memory permits, preserving a 256 MiB safety margin and a
64 MiB workspace allowance. It falls back to CPU on insufficient memory
or allocation OOM. No GPU projection weights are retained between calls;
the conditioning tensor is returned on CPU. TF32 is disabled during the
projection and the previous precision setting is restored. GPU vs CPU
floating point summation order can differ, so parity is tolerance-based.
Logs show projection duration, selected tile size and estimated peak
temporary allocation (not a measured peak).


### Sparse PLE for native text generation

The same request-scoped positional-read backend now covers ordinary Qwen4
generation, MTP (including fallback), and multimodal LLM generation through
the common native runtime, including the OpenAI-compatible API. The
existing resident native tables and decoded-row cache still take priority.
Fully resident native stores skip opening a sparse descriptor. Prefill
lookahead inherits the request's context; small decode/pair gathers use
serial positional reads to avoid thread-pool scheduling overhead. The
descriptor and worker pool close on completion, failure or cancellation.
No new persistent VRAM or host allocations and no launch flags. The log
`Qwen4 generation sparse_PLE:` reports logical row payload, requested
bytes, spans and serial/parallel gather counts. These counters are not
physical disk-read measurements; compare existing prefill PLE I/O logs
and decode throughput on the same prompt, allocator and MTP mode.


### PK calibrator feature interface

Unpatched native Qwen4 CLIP exposes `pk_source_info()`,
`pk_hidden_states(tokens,layers)` and `pk_hidden_state_session(tokens)`.
The latter admits a maximum-length raw-token prompt once and yields a
single-prompt extraction function returning CPU FP32 [B,taps,seq,hidden].
Use raw tokenization (`skip_template=True`) for externally templated
diffusion prompts. Tap 0 is the embedding, taps 1..depth-1 are collapsed
HyperConnection stream means and tap depth is the final learned mixer;
there is no extra RMS normalization. This interface does not apply H3
LoRA/projection or change text generation.


### VRAM lifecycle and graph headroom

Native prompt ownership supports both the legacy current_prompt boolean
and the newer acquire/release prompt reference API. Qwen4 leases are scoped
to generation, conditioning and auxiliary execution; they do not erase
the host application's prompt ownership. Under pressure, admission first
collects unreachable request objects and trims unused allocator memory,
even if no model is eligible for eviction. Only inactive dynamic models
or ordinary models already marked unused by ComfyUI are eligible for
bounded native reclamation; requested models, clones and unknown/active
owners are protected. Vision residency is released after encoding if
the remaining text/draft working set and scratch cannot fit. Graph
headroom is checked again before static QSA and before initial capture.
After generation, request-owned graphs are destroyed and unused allocator
memory is trimmed when warranted; text weights remain native-managed.
The `Qwen4 VRAM lifecycle:` logs report phase, observed free memory and
managed model ownership/residency. This cannot reclaim active external
models or allocations outside the process; the lower-memory graph
fallback remains necessary when the desired working set cannot fit.

Krea2/MOSS conditioning adapters register via `with_pk_conditioning_adapter`.
The native CLIP dispatches tokenization and encoding and preserves the adapter
on native clones, independently of the shared runtime. Raw tokenization is
available through `pk_raw_tokenize`. An unpatched CLIP still deliberately
rejects diffusion conditioning; it cannot infer which target/key to use.

## Expert calibration and optional tiled storage

The converter compares the first-64-row codebook with a candidate from
eight windows spanning both halves of each sampled expert. The lower mean
relative L2 error on a spread probe wins (ties keep the previous table).
The full per-expert fallback checks still apply. These are weight probes,
not model accuracy tests. Use original HF shards. The updated recipe has
a new resume fingerprint. Use a new output name for an older partial job.

The optional strata_tiles input (CLI --strata-tiles) writes experimental
v3 storage. The default remains native v2. In v3, W3/W4 packed codes use
[E,N/16,K/256,16,96 or 128] with 64 low + 32 high bytes per W3 tile row.
Side tensors, expert IDs, INT8 and unquantized groups retain their original
layout. Each tiled matrix is reversed and byte checked during conversion.
The current native loader reverses tiles on CPU, which can increase CPU RAM
and load time. No direct CUDA tile consumer or Strata GGUF compatibility is
implied. Keep the original checkpoint for comparisons.
