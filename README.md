# ComfyUI Native LLM API

An OpenAI-compatible API gateway implemented as a ComfyUI custom node. Inference is submitted as normal ComfyUI workflows using the native `CLIPLoader` and `TextGenerateV2` nodes, retaining ComfyUI's model loading, native quantization, memory management, and MTP where supported.

**Status:** native incremental streaming and SillyTavern compatibility implementation committed. GitHub Actions static/unit tests pass; a live ComfyUI GPU integration test is still required.

## Install

Clone into `ComfyUI/custom_nodes/ComfyUI-Native-LLM-API` and restart ComfyUI. Requires a version of ComfyUI with the native `TextGenerateV2` node (v0.45.0 recommended).

Open **Native LLM API** from the left sidebar. This single sidebar item retains **Settings** and **Chat** tabs. Settings selects a text-encoder checkpoint from `ComfyUI/models/text_encoders`, sampling, and MTP options, and displays the generated API key. Chat remains the lightweight diagnostic view (streaming output, in-memory conversation history, Stop and Clear). Its **Full chat** button opens a large modal inside ComfyUI. Both interfaces use the same `/v1/chat/completions` API. Neither creates a second model engine, and the existing Chat tab remains inside the ComfyUI sidebar.

SillyTavern: **Chat Completion** > **Custom (OpenAI-compatible)**, URL `http://127.0.0.1:8188/v1` (or `http://COMFY-LAN-IP:8188/v1`), API key from sidebar, model from `/v1/models`.

## Endpoints

- `GET /v1/models` and `GET /v1/models/{model_id}`
- `POST /v1/chat/completions` and `POST /v1/completions`
- `GET /native_llm_api/settings`, `POST /native_llm_api/settings`
- `GET /native_llm_api/status`, `POST /native_llm_api/free`

Requests to `/v1/*` require `Authorization: Bearer <API key>`. Inference is queued in ComfyUI's normal execution queue. API and UI share the ComfyUI listening host/port.

## Known limitations (not hidden)

- **True incremental SSE:** the gateway observes accepted token IDs after native ComfyUI progress updates, including Qwen3.5 MTP commit batches. Tokens are decoded and streamed during inference. A small trailing text buffer protects against tokenizer boundary changes, and very short responses may appear only at completion. This relies on internal ComfyUI progress implementation and must be retested when ComfyUI changes.
- Qwen3.5/Qwen3.8 chat-family checkpoints use native role markers for multi-turn conversations. Other native text encoders receive a role-labelled transcript wrapped in their own template; exact multi-turn semantics depend on tokenizer.
- **Best-effort function calling:** OpenAI function/tool descriptions are included in the native prompt. The model must generate function-call JSON that is parsed into OpenAI tool_calls; function-call responses are buffered until complete, even with stream=true. No guarantee of schema adherence, and functions are never executed by this server.
- **JSON object mode:** response_format={"type":"json_object"} uses prompting and validates the complete result. This is not constrained decoding and does not guarantee a valid object on the first attempt.
- No logprobs, strict JSON Schema constrained decoding, embeddings or reranking. Images require a supported native vision checkpoint; unsupported models are explicitly rejected.
- ComfyUI itself is commonly unauthenticated. The API key protects the `/v1` routes but does not secure the ComfyUI web UI or custom-node admin settings. Do not expose ComfyUI directly to the public Internet.
- `stop` strings are detected after committed native tokens are decoded; when encountered, native generation is interrupted at the next progress update (with native cleanup). Stops are also trimmed from the final text.
- Prompt and completion usage counts are derived from the native tokenizer input and accepted generated token IDs. For text-only requests they are included in regular replies and optionally in the final SSE usage chunk.
- Native VRAM management is automatic; launch-time features such as `--use-ck-attention` must be set when ComfyUI starts.

This project does not use llama.cpp, vLLM, or transformers generation engines.


## Streaming and advanced compatibility

OpenAI-compatible request example (replace KEY and model name):

```bash
curl -N http://127.0.0.1:8188/v1/chat/completions \
  -H "Authorization: Bearer KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"model.safetensors","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Hi"}],"max_tokens":128,"temperature":0.7,"min_p":0.05,"top_k":64,"mtp":"auto"}'
```

Supported options include max_tokens, max_completion_tokens, temperature, top_p, top_k, min_p, repetition_penalty (or rep_pen), presence_penalty, seed, stop, thinking, mtp and stream. Unsupported sampling features such as nonzero frequency_penalty are rejected rather than silently ignored.

**Seed contract:** omit `seed` (or set it to `null`) for a fresh random 32-bit seed on each sampled request. Supply a nonnegative integer, including `0`, for a fixed seed. `-1` is a client UI convention, not an OpenAI random-seed sentinel, and is rejected. If sampling is disabled or temperature is zero, a random seed does not make greedy decoding stochastic. These rules apply to both chat completions and text completions.

When reasoning is enabled, thought tokens are emitted as reasoning_content and ordinary reply tokens as content. Native stop sequences are processed against assistant content, not reasoning.

When OpenAI tools are supplied, the model is instructed to respond with a JSON tool-call object. This is prompt-based tool calling, not a native constrained tool decoder. Client tool execution and tool-result messages remain client responsibilities. In that mode streaming output is held until a complete function call can be parsed.

### Tests

GitHub Actions runs Python syntax checks, JavaScript syntax checks, settings tests, accepted-token/MTP-stream capture tests, and JSON/tool compatibility tests. GPU streaming behavior and SillyTavern end-to-end compatibility need a ComfyUI installation with a supported native model for final verification.

## Native GPU compatibility and chat privacy

- For a known W4A8 ConvRot CUDA shared-memory launch error (`convrot fused kernel shared memory request`), API inference retries through Comfy Kitchen’s existing two-pass rotation/INT8 quantization and chunked W4A8 GEMM backend. Other error types are not swallowed. The fallback applies only during API inference, preserves quantized weights and native ComfyUI memory management, and may be slower than a working fused kernel. **It requires a Kitchen version with `w4a8_codebook_gemm_chunked`; upgrade ComfyUI and Kitchen if your version lacks it.**
- API user messages, system instructions and assistant completions are not written into ComfyUI queue input or history. They are held in a request-scoped Python memory session and released when the request ends. ComfyUI history receives only a request identifier and a `completed` status. The model still processes the message in RAM/VRAM; OpenAI API clients receive the answer. This is not a general-purpose disabling of ComfyUI or system-wide logging, nor does it retroactively delete earlier history entries.
- API client output is available only during the HTTP request. If the client disconnects or generation times out, the private session is released and no chat text persists in the native ComfyUI prompt history.

## SillyTavern video-generator: first-frame image context

The **Prepare Video Prompt → Include first frame with LLM request** setting
uses SillyTavern's `generateQuietPrompt({ quietPrompt, quietImage })` mechanism.
SillyTavern attaches `quietImage` to the **system-role** quiet prompt as an
OpenAI `image_url` content part:

```json
{"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail":"high"}}
```

This API accepts that shape, including system-role images. It also accepts
standard user-role image parts, JPEG/PNG/WebP data URLs, and public HTTPS URLs.
SillyTavern typically converts locally hosted images into embedded data URLs
before sending the request.

- **Checked:** The prompt text, RP conversation, and first-frame image are
  passed to the native vision tokenizer. The first image is associated with
  `<Picture 1>` and an actual image embedding token. Subsequent images are
  `<Picture 2>`, etc., in original content order.
- **Unchecked:** No image part reaches the LLM. The first-frame image
  remains available to the separate ComfyUI video-generation workflow.
- The API preserves, without alteration, the video generator's instructions
  defining `<Picture 1>` as the exact FIRST FRAME. It leaves image/RP
  precedence, scene continuity, and subsequent action to those instructions.
- Native vision-capable Qwen3.5/Qwen3.8 and Gemma4 checkpoints are supported.
  Text-only models must not be presented as vision-capable.
- The endpoint returns **text descriptions/prompts**, not rendered video.

Media data remains in request-scoped RAM and never enters ComfyUI prompt
graph inputs, outputs, or `/history`. Per request limits: eight still frames,
32 MiB total compressed media and 16 megapixels total. HTTPS image URLs
must resolve exclusively to public IPs and return an image directly without
redirects; local/private URLs and animated images are refused.

**SillyTavern setting:** Enable inline-image sending for the Custom
OpenAI-compatible Chat Completion model. The video generator's own checkbox
still independently controls whether quiet LLM generation includes the image.

### Verify first-frame images actually reach the native model

Do not infer image support from a Qwen/Gemma model filename, or from an LLM
response. Some quantized checkpoints omit the vision encoder. The API now
inspects safetensors tensor names for a vision tower and fails with HTTP 422
when the selected checkpoint has no detected visual-encoder weights.
At runtime it compares the number of incoming `image_url` parts with the
number of **actual native image embedding objects** produced by the tokenizer.
A mismatch fails explicitly rather than returning a successful text-only answer.

The existing **Native LLM API → Settings → Check image status** button
displays only sanitized counts and an image-processing stage. The same data
is available from `GET /native_llm_api/status` under `last_vision_request`.
Neither endpoint includes prompts, image pixels, URLs or response text.

| Stage | Meaning |
|---|---|
| `text_only` | No image parts were attached to this API request |
| `image_received` | `image_url` part found in the incoming OpenAI messages |
| `images_decoded` | Image data decoded/validated successfully |
| `checkpoint_missing_vision` | Checkpoint has no detected visual-encoder tensors; rejected |
| `tokenizer_missing_images` | Image supplied but native tokenizer did not bind its image token; rejected |
| `vision_embeddings_verified` | Image tokens bound successfully; generation underway |
| `completed_with_vision` | Generation finished with matching image embeddings |

If a SillyTavern video prompt shows `text_only`, verify its
**Include first frame with LLM request** checkbox and SillyTavern's
**Send inline images** setting under the Custom OpenAI-compatible provider.
The `prompt: undefined` field in a chat-completion debug object is normal:
chat-completions use `messages` instead of `prompt`.

Note: a text-only prompt-token count is not proof that vision was processed.
For prompts containing image embedding objects, native token usage accounting
may be unavailable because image embeddings are not ordinary text token IDs.

### Verify incoming media in the ComfyUI console

The API emits **counts only**, without logging user prompts, image URLs, base64
payloads, decoded pixels, or assistant responses:

```text
[Native LLM API] request media: image_parts=1
[Native LLM API] image handling: decoded=1 vision_weights=present
[Native LLM API] native image embeddings: expected=1 bound=1
```

If the first line shows `image_parts=0`, the request contains no inline
image regardless of SillyTavern's generation settings log. Open the browser's
developer tools, inspect **Network → /api/backends/chat-completions/generate →
Request Payload → messages**, and check for an `image_url` content part.
SillyTavern's top-level `prompt: undefined` debug value does not indicate
whether `messages` contains an image.

Avoid copying complete base64 data URLs or private chat text into bug reports.


## Shared ComfyUI CLIP/LLM loading

**Native LLM API and regular ComfyUI `CLIPLoader` now reuse the same weights.**
At startup the extension wraps the stock `comfy.sd.load_clip` entry point
used by both. When the checkpoint and effective loader configuration match:

- **ComfyUI CLIP first → LLM API second:** the API receives a distinct
  `CLIP.clone()` backed by the already-loaded underlying model.
- **LLM API first → ComfyUI CLIP second:** the normal node gets a clone
  backed by the exact same model weights.
- **No duplicate checkpoint deserialization or second model allocation**
  occurs for a cache hit. Separate CLIP wrappers protect per-workflow
  tokenizer settings and model-patcher options while ComfyUI continues
  managing shared VRAM residency and dynamic offloading.
- **Across separate workflow runs:** ComfyUI's classic output cache prunes
  previous results at the beginning of another prompt, so the extension
  retains **one** clean CLIP wrapper to bridge runs; other cached wrappers
  are weak references.
- **Unloading:** both ComfyUI's normal unload operation and the API's
  **Unload models** button clear this retained wrapper. CLIP objects still
  owned by active workflows are not forcibly destroyed.
- **Cache identity:** canonical checkpoint path, file modification
  metadata, list of checkpoints, embeddings directory, and device configuration.
  CLIP type remains part of the key unless the actual safetensors tensor
  metadata confirms a ComfyUI architecture with type-independent loading.
  Qwen3.5/3.8 27B is verified as such and can share between `minimax` and
  `stable_diffusion`. Different model families, custom model operations,
  and forced non-dynamic patchers remain isolated.
- **Scope:** standard ComfyUI loaders using `comfy.sd.load_clip`.
  Alternative GGUF or custom loaders that do not invoke that function
  cannot share through this cache. Different processes also cannot
  directly share Python model weights.
- **Verification:** Native LLM API → Settings shows `Shared ComfyUI CLIP`
  along with `New loads`, `Reused` and `Cached`. The counts are
  also available at `GET /native_llm_api/status` in `shared_clip_cache`.

This prevents repeated deserialization of the same `Qwen3.8` quantized
safetensors checkpoint when it is used both for text generation and for
regular ComfyUI CLIP operations. It does not change sampling, quantization,
model contents, MTP, or the OpenAI wire protocol.

### Match a Qwen3.8 CLIPLoader configured as `minimax`

In **Native LLM API → Settings**, select the identical full checkpoint filename
used by ComfyUI's **Load CLIP** node. Keep **ComfyUI CLIPLoader type** set to
**Auto**, or explicitly select **minimax**.

With `Auto`, the API first looks for the **same checkpoint with the same
embedding-directory and default device settings** already present in the
shared ComfyUI CLIP cache, and chooses its loader type. If nothing is cached,
Qwen3.8 filenames (including `Qwen3.8-27B-...`) default to `minimax`.
Other model filenames retain the old `stable_diffusion` fallback unless
a matching CLIP is cached or a type is explicitly selected.

The model filename must be **exactly the same** on both sides: for example,
a W3A8 checkpoint and a W4A8/MTP checkpoint are distinct models even when
both are Qwen3.8. Device selection must match; ComfyUI CLIPLoader's
`device=default` matches the API's default setting.

For Qwen3.8 27B, ComfyUI's checkpoint detector selects the same
`qwen35_27b` model class and tokenizer regardless of `minimax` versus
`stable_diffusion`. The shared cache now checks the actual safetensors header
for the defining model tensor keys and dimensions, then allows these two loader
types to reuse the exact same underlying weights. Other architectures keep
strict type separation unless separately verified.


## Full chat modal inside ComfyUI

The plugin has **two chat interfaces**, both using the existing OpenAI-compatible
API and ComfyUI native model loading, execution queue, streaming, and VRAM manager:

- **Simple sidebar chat:** Native LLM API → Chat, with streaming, Stop and Clear.
  It remains unchanged and useful for quick diagnostics.
- **Full chat dialog:** Select **Full chat** in the Chat tab, or
  **Open full chat** in Settings. A large, responsive **modal inside the current
  ComfyUI window** opens. Its title bar has maximize/restore and Close controls.
  Escape or clicking outside also closes the dialog.

The modal's assets and internal API proxy are mounted at
`/native_llm_api/modal/` on the **existing ComfyUI HTTP port**. There is **no
additional port, process, server, or browser tab**. The old standalone server
and its 8189 listener were removed. The dialog uses a same-origin iframe to
isolate its CSS and keyboard handling from the ComfyUI workflow editor.

Closing the modal hides it without unmounting the chat. Drafts, in-memory
conversation history and ongoing generation survive closing and reopening.
The sidebar Chat is a separate lightweight conversation.

### Full chat features

- Conversation list, New, Rename, Delete and switching chats
- Streaming response and reasoning, Stop, Regenerate and user-message editing
  (regenerating earlier turns discards any subsequent turns)
- Model picker/refresh, optional per-conversation system prompt
- Generation controls for temperature, top P/K, min P, repetition penalty,
  maximum tokens, thinking and MTP
- PNG/JPEG/WebP images for compatible vision-capable models, with the
  existing native token-binding validation
- Copy, optional browser-local **text-only** history, JSON export/import,
  token usage when available
- A single fixed dark interface; **no themes**

### Privacy and networking

The iframe uses the normal ComfyUI origin. Its internal chat endpoint
dispatches directly to the existing native chat-completions handler **within
the same ComfyUI process and event loop**. The API key is injected server-side,
not passed to the browser, and the handler maintains the same validation,
streaming, native prompt queue, model reuse, and cancellation. There is no
second HTTP connection back to ComfyUI or second copy of an image payload.
The modal endpoint checks same-origin requests and requires a dedicated
header on generation requests.

Text chat history remains in memory unless **Save text conversations in this
browser** is explicitly enabled. Exported and locally saved history contains
only text, never image data URLs or API keys. Restored chats identify any
previously attached images as omitted.

To access the dialog from another device on your trusted LAN, open ComfyUI
normally and use the sidebar control. There is no independent chat port, and
`NATIVE_LLM_WEB_HOST` / `NATIVE_LLM_WEB_PORT` settings are no longer used.
As before, do not expose an unauthenticated ComfyUI instance directly to the
public internet.

### Troubleshooting generation failures

A green **Connected** indicator confirms only that the chat can list models
through the ComfyUI API. It does not prove that the selected checkpoint
loaded or successfully generated tokens. A failed assistant turn now displays
the actual native API/ComfyUI error in the message bubble, while keeping
partial output if any. You can use **Regenerate** after correcting the model,
VRAM or workflow settings. If the server only returns a generic internal
error, inspect the ComfyUI console for its stack trace.


## Sampling diagnostics

For repeated or unexpectedly deterministic responses, compare the two `[Native LLM API]` console lines sharing a request ID. `sampling request` reports the gateway's fixed/random seed choice, effective seed and sampling parameters; `native sampling request` reports the values actually passed to `CLIP.generate`. In random mode, consecutive requests should ordinarily have different seeds at both boundaries. With sampling disabled or temperature zero, no random seed is used. A top-k of 1 can also make output deterministic. Distinct seeds do not guarantee distinct text. Logs contain sampling metadata only, not prompts, images or generated responses. These diagnostics do not change inference behavior.
