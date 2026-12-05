# Qwen4 native ComfyUI support — development branch

**Status: experimental native text runtime implemented; real-checkpoint GPU validation pending.** All other models remain on ComfyUI's
existing loader path. No ComfyUI base files are changed.

## Intended integration

1. Stock **Load CLIP** calls `comfy.sd.load_clip`.
2. The existing `shared_clip_cache` intercepts that call once.
3. The Qwen4 dispatcher probes the safetensors **header, not tensor bytes**.
   Unknown models go straight to ComfyUI.
4. Once inference is implemented, this dispatcher will create a standard
   `comfy.sd.CLIP` backed by Qwen4 PyTorch, tokenizer and ModelPatcher.
5. Stock **Generate Text**, the API, and both chat interfaces can then
   reuse the CLIP model through the shared cache.

The first milestone deliberately **raises a clear "implementation pending"
error** when attempting to load Qwen4. Returning a dummy CLIP before
implementing the model would only move the failure into Generate Text.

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
W3A8 matrix operations are not tested or implemented by this milestone.

## Milestones

- [x] `qwen4-dev` isolated from `main`
- [x] Inspect safetensors header without loading any tensor data
- [x] Infer model signature and safely read compatible sidecar settings
- [x] Register optional custom loader with the existing single CLIP hook
- [x] Do not intercept other architectures or disturb shared caching
- [x] Raise an explicit pending-inference exception for recognized Qwen4
- [x] Detection, sharding and loader-cache regression tests
- [ ] Implement native PyTorch Qwen4 MoE, PLE, QSA, HyperConnections
- [ ] Build tokenizer and token-ID-aware prefill/decode/cache
- [ ] Construct a genuine ComfyUI CLIP and ModelPatcher
- [ ] Verify standard Load CLIP → Generate Text
- [ ] Test converted W3A8 checkpoints and offloading
- [ ] Integrate correct Qwen4 chat formatting, vision and MTP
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
group keys. The future runtime must map routing IDs to group/local indices.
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

**Qwen4 inference remains unimplemented.** Vision and MTP are preserved
by default; working image/video and speculative decoding require runtime
implementation and validation.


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
These building blocks are not yet wired into a working inference engine.
Vision lazy loading, selective packed-expert offloading and INT8 KV caching
remain runtime tasks. No claimed VRAM reduction is measured until inference
is implemented and benchmarked.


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


## Experimental native text generation

The v2 checkpoint loads through stock CLIPLoader into an actual ComfyUI CLIP/ModelPatcher. The installed official Transformers Qwen4-MoE PyTorch classes supply HyperConnections, QSA, DeltaNet, PLE hashing and DynamicCache. No Transformers pipeline, from_pretrained, accelerate device map, remote Python execution or separate server is used. ComfyUI mixed_precision_ops handles linears and MoEExperts with per-group original-ID routing. PLE/token embeddings stay on CPU; only selected rows are moved. The loader fails closed on missing or extra text tensors and shape mismatches. It uses embedded tokenizer-compat assets. Full GPU text residency is required in this first runtime; partial offload is not implemented. Vision, MTP, diffusion conditioning and persistent GPU cache snapshots are not implemented. Stock Generate Text uses ordinary autoregressive decoding, seeded sampling and token streaming. ModelState continuation is explicitly unsupported until correct chat history formatting and cache reuse are implemented. Requires an installed official Transformers build that exposes transformers.models.qwen4_moe and its DynamicCache API. Existing v2 files do not need conversion again. No full-checkpoint inference has been run by CI.

A CPU reference parity CI job on qwen4-dev installs the official Transformers source at commit 08641c5b43aff7e606734299c606e3a62171bc5f and exercises a tiny Qwen4 model with sharded PLE, mixed routing groups, prefill and recurrent decode. This does not test CUDA/ComfyUI quantized kernels.

## Qwen4 Generate Text compatibility (experimental)

The native runtime currently supports **text input only**. The standard and
LatentTalentEnhancedGenerateText nodes may expose optional image, video and
audio sockets. Empty/disconnected sockets (including named None entries in
Autogrow dictionaries) are ignored. If actual media is connected, the loader
reports which inputs are present and refuses inference rather than silently
discarding the media. To test text generation, disconnect all media inputs.

Some ComfyUI builds lack `comfy.text_encoders.token_stream`. Qwen4 now uses
that progress reporter when available, checks legacy `llama` exports, and
falls back to **no incremental text preview** when neither exists. The final
text generation output still returns normally. Other missing dependencies
continue to raise actual errors, rather than being suppressed.

These compatibility changes do not enable Qwen4 vision, audio, or MTP.


## Experimental MTP decoding

Select **auto** or **2** in Generate Text to request one draft token per
two-token verification pass. **off** retains ordinary decoding. Other depth
and tree modes are not implemented yet. This first path supports text-only
requests; image/video requests and QWEN4_PROFILE_DECODE=1 use ordinary decoding.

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
