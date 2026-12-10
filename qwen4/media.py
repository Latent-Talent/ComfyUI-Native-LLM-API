"""Experimental Qwen4 image/video preprocessing and native vision prefill.

Only installed compatibility processor classes and bundled configuration are used. No model-repo
Python is executed, no duplicate language model is loaded.
"""
import logging
from contextlib import contextmanager
from types import SimpleNamespace

import torch

LOG = logging.getLogger("native_llm_api.qwen4.media")
MEDIA_KEY = "_qwen4_media"


def _frames(value, video=False):
    """Comfy IMAGE is BHWC float [0,1]; a video is a batch of frames."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [x for item in value.values() for x in _frames(item, video)]
    if isinstance(value, (list, tuple)):
        return [x for item in value for x in _frames(item, video)]
    if not isinstance(value, torch.Tensor):
        raise TypeError("Qwen4 media requires ComfyUI IMAGE tensors")
    if not value.numel():
        return []
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if value.ndim != 4 or value.shape[-1] not in (1, 3, 4):
        raise ValueError("Qwen4 expected HWC or BHWC image/video frames")
    if value.is_floating_point():
        value = (value.detach().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
    elif value.dtype == torch.uint8:
        value = value.detach().cpu()
    else:
        raise TypeError("Qwen4 media requires float [0,1] or uint8 frames")
    if value.shape[-1] == 1:
        value = value.expand(*value.shape[:-1], 3)
    value = value[..., :3].contiguous()
    return [value] if video else list(value.unbind(0))


def collect_media(kwargs):
    images = _frames(kwargs.get("image")) + _frames(kwargs.get("images"))
    videos = _frames(kwargs.get("video"), True) + _frames(kwargs.get("videos"), True)
    return images, videos


def load_processor(path, tokenizer):
    import json
    from safetensors import safe_open
    # Qwen3VL shares the Qwen2VL image processor; only its video processor
    # and combined processor have Qwen3VL-specific classes. See upstream
    # AutoImageProcessor's qwen3_vl mapping.
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    from .bundle import read_manifest, read_asset
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        manifest = read_manifest(reader)
        def settings(names, component):
            for root in ("tokenizer-compat/", ""):
                for name in names:
                    asset = root + name
                    if asset in manifest["assets"]:
                        obj = json.loads(read_asset(reader, asset, manifest))
                        if component in obj:
                            return obj[component]
                        if name != "processor_config.json":
                            return obj
            raise ValueError("Qwen4 bundle missing " + component + " configuration")
        image_cfg = settings(("image_processor_config.json", "preprocessor_config.json",
                              "processor_config.json"), "image_processor")
        video_cfg = settings(("video_preprocessor_config.json", "video_processor_config.json",
                              "processor_config.json"), "video_processor")
    return Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor.from_dict(image_cfg),
                            video_processor=Qwen3VLVideoProcessor.from_dict(video_cfg),
                            tokenizer=tokenizer, chat_template=tokenizer.chat_template)


def prepare_media(processor, config, text, kwargs, return_word_ids=False):
    images, videos = collect_media(kwargs)
    if not images and not videos:
        raise ValueError("Qwen4 media request has no frames")
    if kwargs.get("skip_template"):
        raise ValueError("Qwen4 multimodal requests require the default chat template")
    for name in ("image", "video"):
        if getattr(processor, name + "_token_id") != config[name + "_token_id"]:
            raise ValueError("Qwen4 compatibility processor token ID mismatch: " + name)
    # API transcripts already carry one native image placeholder at each
    # original message position. Do not prepend a second set via the template.
    image_marker = "<|image_pad|>"
    explicit_images = text.count(image_marker)
    if explicit_images:
        if explicit_images != len(images) or videos:
            raise ValueError("Qwen4 explicit image placeholders do not match supplied images (or mixed video input)")
        content = [{"type": "text", "text": text}]
    else:
        content = [{"type": "image"} for _ in images] + [{"type": "video"} for _ in videos]
        content.append({"type": "text", "text": text})
    messages = []
    if kwargs.get("system_prompt"):
        messages.append({"role": "system", "content": kwargs["system_prompt"]})
    messages.append({"role": "user", "content": content})
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=bool(kwargs.get("thinking")),
        reasoning_effort="high" if kwargs.get("thinking") else "off")
    if explicit_images and rendered.count(image_marker) != len(images):
        raise ValueError("Qwen4 chat template did not preserve explicit image placeholders")
    # Input images are already decoded. ComfyUI video sockets supply frames
    # at an assumed 24 FPS; use upstream sampling and timestamp generation.
    options = {"text": [rendered], "return_tensors": "pt",
               "add_special_tokens": False, "return_mm_token_type_ids": True}
    if images:
        options["images"] = [x.numpy() for x in images]
        options["images_kwargs"] = {"size": {"shortest_edge": 65536, "longest_edge": 1048576}}
    if videos:
        options["videos"] = [x.numpy() for x in videos]
        options["videos_kwargs"] = {"do_sample_frames": True, "fps": 2,
                                    "video_metadata": [{"fps": 24.0, "total_num_frames": len(x)}
                                                       for x in videos],
                                    "max_frames": 128}
    batch = processor(**options)
    ids = batch["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("Qwen4 accepts one multimodal prompt at a time")
    types = batch.get("mm_token_type_ids")
    if types is None or types.shape != ids.shape:
        raise ValueError("Qwen4 compatibility processor omitted multimodal token types")
    for name, values, modality in (("image", images, 1), ("video", videos, 2)):
        if values and not torch.any(types == modality):
            raise ValueError("Qwen4 processor omitted " + name + " tokens")
    tokens = [(i, 1.0, j) if return_word_ids else (i, 1.0)
              for j, i in enumerate(ids[0].tolist())]
    # Keep qwen4 first for native Generate Text's prompt decoding.
    payload = {k: batch[k].cpu() for k in ("mm_token_type_ids", "pixel_values",
               "pixel_values_videos", "image_grid_thw", "video_grid_thw") if k in batch}
    return {"qwen4": [tokens], MEDIA_KEY: payload}


def replace_embeddings(embeds, ids, token_id, features):
    mask = ids == token_id
    if features.ndim != 2 or features.shape[-1] != embeds.shape[-1]:
        raise ValueError("Qwen4 vision feature width mismatch")
    if int(mask.sum()) != features.shape[0]:
        raise ValueError("Qwen4 media token/feature count mismatch")
    return embeds.masked_scatter(mask.unsqueeze(-1), features.to(embeds))


def positions(config, ids, payload):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel
    proxy = SimpleNamespace(config=config)
    proxy.get_vision_position_ids = Qwen4MoeModel.get_vision_position_ids.__get__(proxy)
    # Upstream get_rope_index is stateless and does not require a second text model.
    return Qwen4MoeModel.get_rope_index(
        proxy, ids, payload["mm_token_type_ids"].to(ids.device),
        image_grid_thw=payload.get("image_grid_thw"),
        video_grid_thw=payload.get("video_grid_thw"))


class MediaMTPPrefill:
    """Request-local vision embeddings and target M-RoPE position mapping.

    Cache lengths are physical token counts, never rotary coordinates.
    The draft consumes the next token's embedding at the position of its
    corresponding target hidden state (one token earlier). Both streams
    use the original prompt positions and the same continuation delta.
    """
    def __init__(self, embeddings, position_ids, delta, prompt_length):
        if (embeddings.ndim!=3 or embeddings.shape[:2]!=(1,prompt_length)
                or position_ids.shape!=(3,1,prompt_length)
                or position_ids.dtype!=torch.long
                or delta is None or delta.numel()!=1 or delta.dtype!=torch.long):
            raise ValueError("Qwen4 multimodal MTP prompt geometry mismatch")
        self.embeddings=embeddings
        self.position_ids=position_ids
        self.delta=delta.reshape(1,1,1)
        self.prompt_length=prompt_length

    def embedding_slice(self,start,width,device):
        if start<0 or width<1 or start+width>self.prompt_length:
            raise ValueError("Qwen4 multimodal MTP embedding slice outside prompt")
        return self.embeddings[:,start:start+width].to(device)

    def positions(self,start,width,device):
        if start<0 or width<1:
            raise ValueError("Invalid Qwen4 multimodal MTP position span")
        stop=start+width
        pieces=[]
        if start<self.prompt_length:
            pieces.append(self.position_ids[:,:,start:min(stop,self.prompt_length)].to(device))
        if stop>self.prompt_length:
            continuation=torch.arange(max(start,self.prompt_length),stop,device=device,dtype=torch.long)
            pieces.append(continuation.view(1,1,-1).expand(3,1,-1)+self.delta.to(device))
        return pieces[0] if len(pieces)==1 else torch.cat(pieces,dim=-1)


def shifted_media_draft_chunk(last,wide,selected):
    """Align the previous target residual with each next-token embedding."""
    if wide.shape[:2]!=selected.shape[:2] or wide.shape[1]==0:
        raise ValueError("Qwen4 multimodal MTP draft chunk mismatch")
    if last is None:
        return wide[:,:-1],selected[:,1:]
    return torch.cat((last,wide[:,:-1]),dim=1),selected


class Qwen4CLIPVisionEncoder(torch.nn.Module):
    """Independently managed vision model; name matches the viewer's slot type."""
    def __init__(self, tower):
        super().__init__()
        self.tower = tower

    def get_dynamic_vram__units(self):
        return [self.tower.patch_embed, self.tower.pos_embed, *self.tower.blocks,
                self.tower.merger], []

    def forward(self, pixels, grid_thw):
        return self.tower(pixels, grid_thw=grid_thw)


class VisionSource:
    """Lazy, independently managed source-precision vision weights."""
    def __init__(self, path, config, dtype):
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
        self.path = path
        self.config = Qwen4MoeConfig.from_dict(config)
        self.dtype = dtype
        self._vision_patcher = None
        self._vision_key = None

    def weight_bytes(self):
        from safetensors import safe_open
        with safe_open(str(self.path), framework="pt", device="cpu") as reader:
            # Conservative BF16 estimate from header slices, without reading weights.
            import math
            return sum(math.prod(reader.get_slice(k).get_shape()) * 2
                       for k in reader.keys() if k.startswith("model.visual."))

    @torch.no_grad()
    def _build(self, text_patcher):
        from .checkpoint_reader import checkpoint_reader
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
        # Instantiate on CPU to initialize nonpersistent rotary buffers correctly.
        cfg = self.config.vision_config
        cfg._attn_implementation = "sdpa"
        tower = Qwen4MoeVisionModel(cfg).eval()
        prefix = "model.visual."
        from .residency import castable_vision_linears
        with checkpoint_reader(self.path,dynamic=text_patcher.is_dynamic()) as reader:
            state = {k[len(prefix):]: reader.get_tensor(k)
                     for k in reader.keys() if k.startswith(prefix)}
            if not state:
                raise ValueError("Qwen4 checkpoint has no preserved vision weights")
            tower.load_state_dict(state, strict=True, assign=True)
            del state
        # Preserve the original runtime's source-to-compute dtype conversion
        # but let ComfyUI perform the device placement and eviction.
        tower.to(dtype=self.dtype)
        if text_patcher.is_dynamic():
            castable_vision_linears(tower, self.dtype)
        return Qwen4CLIPVisionEncoder(tower).eval()

    @contextmanager
    def _managed_vision(self, text_patcher, scratch):
        from .residency import managed_auxiliary,prepare_auxiliary,release_auxiliary,load_managed,prompt_lease
        if not text_patcher.is_dynamic():
            # Full residency may not fit both models. Preserve sequential mode.
            with managed_auxiliary(self._build(text_patcher),text_patcher,scratch,joint=False) as active:
                yield active
            return
        key=(str(text_patcher.load_device),str(text_patcher.offload_device),self.dtype)
        if self._vision_patcher is None or self._vision_key!=key:
            if self._vision_patcher is not None:
                release_auxiliary(self._vision_patcher)
                self._vision_patcher=None
            self._vision_patcher=prepare_auxiliary(self._build(text_patcher),text_patcher)
            self._vision_key=key
            LOG.info("Qwen4 vision patcher initialized for native joint residency")
        else:
            LOG.info("Qwen4 reusing native vision patcher")
        vision=self._vision_patcher
        before=text_patcher.loaded_size()
        try:
            # Both models stay under native memory management; no permanent
            # VRAM reservation or raw CUDA tensor caching.
            with prompt_lease(vision):
                load_managed([text_patcher,vision],scratch)
                LOG.info("Qwen4 joint vision admission: text resident %.2f -> %.2f GiB; vision %.2f GiB",
                         before/(1<<30),text_patcher.loaded_size()/(1<<30),vision.loaded_size()/(1<<30))
                yield vision.model
        finally:
            LOG.info("Qwen4 vision finished: text resident %.2f GiB; vision %.2f GiB",
                     text_patcher.loaded_size()/(1<<30),vision.loaded_size()/(1<<30))

    def release_for_decode(self,text_patcher,scratch,mtp=False):
        """The vision result is already on CPU; shed its VRAM when needed."""
        import comfy.model_management as mm
        from .residency import release_auxiliary,GIB
        vision=self._vision_patcher
        if vision is None or not text_patcher.is_dynamic() or vision.loaded_size()<=0:
            return
        device=text_patcher.load_device
        if torch.device(device).type!="cuda":
            return
        remaining=max(0,text_patcher.model_size()-text_patcher.loaded_size())
        reserve=max(0,int(scratch))+int(mm.extra_reserved_memory())+(512*(1<<20) if mtp else 0)
        target=min(int(mm.get_total_memory(device)),remaining+reserve)
        before=int(mm.get_free_memory(device))
        if before<target:
            resident=vision.loaded_size()
            release_auxiliary(vision)
            LOG.info("Qwen4 VRAM lifecycle: stage=vision_to_decode vision_resident=%.2f -> %.2f GiB available=%.2f -> %.2f GiB",
                     resident/GIB,vision.loaded_size()/GIB,before/GIB,mm.get_free_memory(device)/GIB)

    @torch.no_grad()
    def encode(self, model, ids, payload, device, text_patcher, scratch):
        import comfy.model_management as mm
        with self._managed_vision(text_patcher,scratch) as active:
            # Embedding lookup only uses the deliberately host-resident table.
            embeds = model.embed_tokens(ids)
            for key, grid, token in (("pixel_values", "image_grid_thw", self.config.image_token_id),
                                     ("pixel_values_videos", "video_grid_thw", self.config.video_token_id)):
                if key not in payload:
                    if torch.any(ids == token):
                        raise ValueError("Qwen4 media placeholder without pixel data")
                    continue
                mm.throw_exception_if_processing_interrupted()
                features = active(payload[key].to(device=device, dtype=self.dtype),
                                  grid_thw=payload[grid].to(device)).pooler_output
                embeds = replace_embeddings(embeds, ids, token, features)
                del features
            pos, delta = positions(self.config, ids, payload)
            return embeds.cpu(), pos, delta
