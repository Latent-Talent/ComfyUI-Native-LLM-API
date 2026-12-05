# Qwen4 native ComfyUI support — development branch

**Status: phase 1 (checkpoint recognition and dispatch) implemented.
Qwen4 inference is not implemented.** All other models remain on ComfyUI's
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
sibling directory and published only after validation; failed conversions
must be restarted. Ensure sufficient disk
space for the output (potentially large because embeddings, vision and MTP
are preserved). No additional complete payload is written.

Only explicit eligible language projections and expert banks are quantized.
All vision, MTP, router, HyperConnection, sparse indexer, recurrent buffers
and unrecognized weights are copied verbatim. Ineligible dimensions are
preserved, not padded silently. Each expert matrix is quantized independently
with Comfy Kitchen W3A8 ConvRot, and component tensors are stacked along the
expert axis. A matrix or whole expert bank exceeding --max-error (default 20%
relative reconstruction error) is copied unchanged and logged. This is a
weight-space check, not a guarantee of generation quality.

### Native loader contract

Original names remain present, but a quantized weight holds packed bytes,
not the original dense shape. For ordinary linears the companion keys are
<module>.weight_s_rel, <module>.weight_s_channel, <module>.weight_codebook
and <module>.comfy_quant. For stacked expert parameters without a .weight
suffix, companions are appended directly to the parameter name. The embedded manifest (qwen4.bundle.read_manifest) maps each original name
to its components, original shape/dtype and expert axis. Use
qwen4.bundle.read_asset for the original tokenizer/processor assets; do not
send reserved __qwen4_bundle__. tensors into model parameter loading. Use it to dispatch each expert with the correct packed layout; do not
feed stacked banks to ordinary dense Linear. Embedding INT8 uses weight_scale
and int8_tensorwise metadata. The copied HF config is architectural metadata,
not an assertion that Transformers can directly load packed weights.

**The converter does not implement Qwen4 inference.** The current CLIP
dispatcher still refuses Qwen4 until native runtime support exists. Vision
and MTP tensors are preserved, but working multimodal inference and
speculative decoding require subsequent loader/generation implementation
and real-checkpoint validation. This format is experimental.
