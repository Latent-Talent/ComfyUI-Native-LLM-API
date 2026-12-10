"""Text-only H3 v5 projection adapter for the existing native Qwen4 runtime.

Format and calibration contract documented by Alissonerdx/TE-PK-Minimax-H3
and alisson-anjos/ComfyUI-H3-Text-Encoders. No second model loader.
"""
import json
import logging
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

LOG = logging.getLogger("native_llm_api.qwen4.h3")
LAYERS = (0, 5, 10, 15, 20, 25, 30, 35, 39, 40)
HIDDEN = 2048
TARGET = 5120
SELECTION = "qwen4_h3_selection"


def forced_ids(text, target, donor):
    """Re-tokenize target pieces independently; select each piece's final donor token."""
    target_ids = target(text, add_special_tokens=False)["input_ids"]
    donor_ids, selection, pending = [], [], []
    for token in target_ids:
        pending.append(token)
        piece = target.decode(pending)
        if "\ufffd" in piece and len(pending) < 4:
            continue
        donor_ids.extend(donor.encode(piece, add_special_tokens=False)
                         or donor.encode(" ", add_special_tokens=False) or [0])
        selection.extend([len(donor_ids) - 1] * len(pending))
        pending = []
    if pending:
        donor_ids.extend(donor.encode(target.decode(pending), add_special_tokens=False)
                         or donor.encode(" ", add_special_tokens=False) or [0])
        selection.extend([len(donor_ids) - 1] * len(pending))
    return donor_ids, selection


def target_tokenizer_dirs(package):
    """Handle both ordinary and PEP 420 namespace packages."""
    roots = []
    filename = getattr(package, "__file__", None)
    if filename:
        roots.append(Path(filename).resolve().parent)
    roots.extend(Path(p).resolve() for p in (getattr(package, "__path__", None) or ()))
    for root in dict.fromkeys(roots):
        candidate = root / "qwen25_tokenizer"
        if candidate.is_dir():
            yield candidate


@lru_cache(maxsize=1)
def target_tokenizer():
    from transformers import AutoTokenizer
    import comfy.text_encoders
    for root in target_tokenizer_dirs(comfy.text_encoders):
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(root), use_fast=True, local_files_only=True)
        except (ValueError, OSError, ImportError, TypeError):
            if not (root / "vocab.json").is_file() or not (root / "merges.txt").is_file():
                continue
            try:
                from transformers import Qwen2TokenizerFast
                tokenizer = Qwen2TokenizerFast(vocab_file=str(root / "vocab.json"),
                                               merges_file=str(root / "merges.txt"))
            except (ValueError, OSError, ImportError, TypeError) as exc:
                LOG.warning("Qwen4 H3 local tokenizer at %s unavailable: %s", root, exc)
                continue
        LOG.info("Qwen4 H3 target tokenizer: %s", root)
        return tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-32B-Instruct",
                                                  use_fast=True, local_files_only=True)
    except (ValueError, OSError, ImportError, TypeError) as exc:
        raise RuntimeError(
            "Qwen4 H3 needs ComfyUI's local qwen25_tokenizer or a locally cached "
            "Qwen/Qwen3-VL-32B-Instruct tokenizer (no model weights required)."
        ) from exc
    LOG.info("Qwen4 H3 target tokenizer: local Hugging Face cache")
    return tokenizer

def tokenize(text, donor):
    ids, selection = forced_ids(str(text), target_tokenizer(), donor)
    # The upstream text-only encoder falls back to its normal tokenizer for
    # empty text. Use its EOS only when no token at all is available.
    if not ids:
        ids = donor.encode(str(text), add_special_tokens=False)
        if not ids:
            eos = donor.eos_token_id
            if eos is None:
                raise ValueError("Empty H3 prompt and no Qwen4 EOS token")
            ids = [int(eos)]
        selection = list(range(len(ids)))
    return {"qwen4": [[(int(i), 1.0) for i in ids]], SELECTION: tuple(selection)}


def normalize_name(name):
    for prefix in ("base_model.model.", "model.language_model.", "language_model.",
                   "transformer.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


class H3Key:
    def __init__(self, path):
        from safetensors import safe_open
        self.path = str(path)
        with safe_open(self.path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if (meta.get("alignment") != "forced_qwen_seg"
                    or tuple(json.loads(meta.get("donor_layers", "[]"))) != LAYERS):
                raise ValueError("Expected the published Qwen4 H3 v5 forced_qwen_seg ten-layer key")
            self.R = f.get_tensor("R")
            self.scale = f.get_tensor("scale").reshape(-1)
            self.source_mean = f.get_tensor("donor_mean").reshape(-1)
            self.target_mean = f.get_tensor("target_mean").reshape(-1)
            if (tuple(self.R.shape) != (len(LAYERS)*HIDDEN, TARGET)
                    or self.scale.numel() != 1 or self.source_mean.numel() != len(LAYERS)*HIDDEN
                    or self.target_mean.numel() != TARGET):
                raise ValueError("Qwen4 H3 key has unexpected projection dimensions")
            factors = {}
            for name in f.keys():
                if not name.startswith("te_lora."):
                    continue
                body, sep, kind = name[len("te_lora."):].rpartition(".")
                if sep and kind in ("lora_A", "lora_B"):
                    module = normalize_name(body)
                    pair = factors.setdefault(module, {})
                    if kind in pair:
                        raise ValueError("Duplicate H3 LoRA factor: " + name)
                    pair[kind] = f.get_tensor(name)
            rank = float(meta.get("lora_rank", 32))
            alpha = float(meta.get("lora_alpha", rank))
            if rank <= 0 or not factors:
                raise ValueError("Expected bundled H3 v5 TE-LoRA factors")
            self.lora_scale = alpha / rank
            self.pairs = {}
            for name, pair in factors.items():
                if set(pair) != {"lora_A", "lora_B"}:
                    raise ValueError("Incomplete H3 LoRA pair: " + name)
                a, b = pair["lora_A"], pair["lora_B"]
                if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
                    raise ValueError("Invalid H3 LoRA shape: " + name)
                self.pairs[name] = (a, b)
        LOG.info("Qwen4 H3 key loaded: %s; %d LoRA modules", self.path, len(self.pairs))

    def project(self, x, strength):
        # CPU float32, matching the published adapter. Bound temporary memory
        # by tiling output columns rather than keeping a second full FP32 key.
        x = x.float().cpu() - self.source_mean.float()
        pieces = []
        for start in range(0, TARGET, 512):
            r = self.R[:, start:start+512].float()
            pieces.append((x @ r) * (self.scale.float() * float(strength))
                          + self.target_mean[start:start+512].float())
        return torch.cat(pieces, dim=-1)


@lru_cache(maxsize=2)
def _cached_key(path, mtime_ns, size):
    return H3Key(path)


def load_key(path):
    p = Path(path).resolve()
    stat = p.stat()
    return _cached_key(str(p), stat.st_mtime_ns, stat.st_size)


def collapse_hidden(x, hidden, streams, embedding=False):
    if x.ndim != 3 or x.shape[-1] != hidden * streams:
        raise RuntimeError("Unexpected Qwen4 residual-stream tensor shape")
    x = x.unflatten(-1, (streams, hidden))
    return x[..., 0, :] if embedding else x.float().mean(-2).to(x.dtype)


@contextmanager
def capture_layers(model, layers, hidden, streams, result):
    """Capture only requested states before final mixing; release handles on error."""
    handles = []
    try:
        def save(index, value):
            if not isinstance(value, torch.Tensor):
                raise RuntimeError("Unexpected Qwen4 layer output")
            if index != len(model.layers):
                value = collapse_hidden(value, hidden, streams, embedding=index == 0)
            # Keep each small collapsed tap on the execution device until
            # the chunk completes. Avoid ten blocking device-to-host copies.
            result[index] = value.detach().contiguous()

        if 0 in layers:
            handles.append(model.layers[0].register_forward_pre_hook(
                lambda m, args: save(0, args[0])))
        for index in layers:
            if 0 < index < len(model.layers):
                def hook(m, args, output, index=index):
                    save(index, output)
                handles.append(model.layers[index-1].register_forward_hook(hook))
        if len(model.layers) in layers:
            def final(m, args, output):
                save(len(model.layers), output)
            handles.append(model.hyper_connection_mixer.register_forward_hook(final))
        yield
    finally:
        for handle in handles:
            handle.remove()


def collect_chunk(captures, layers):
    """One transfer per prefill chunk, with the original FP32 feature contract."""
    return torch.stack([captures[i] for i in layers], dim=0).to(device="cpu", dtype=torch.float32)


def stage_lora_factors(pairs, device, dtype):
    """Pack factors on CPU, upload in one operation and return shape views.
    The allocation lives only for the request, never in shared VRAM caches."""
    if not pairs:
        return {}
    flattened=[]
    shapes=[]
    for name, (a,b) in pairs.items():
        shapes.extend(((name, a.shape, a.numel()), (name, b.shape, b.numel())))
        flattened.extend((a.detach().reshape(-1).to(device="cpu",dtype=dtype),
                          b.detach().reshape(-1).to(device="cpu",dtype=dtype)))
    packed=torch.cat(flattened).to(device=device, non_blocking=True)
    result={}
    offset=0
    for name, shape, size in shapes:
        result.setdefault(name,[]).append(packed[offset:offset+size].view(shape))
        offset+=size
    return result


@contextmanager
def lora_hooks(model, pairs, scale, *, device=None, dtype=None):
    """Scoped residuals on existing quantized linears; never merge weights."""
    if not scale:
        yield
        return
    modules = dict(model.named_modules())
    matched = {}
    for name, (a, b) in pairs.items():
        candidates = [n for n in modules if n == name or n.endswith("." + name)]
        if len(candidates) != 1:
            raise ValueError("H3 LoRA module missing or ambiguous: " + name)
        mod = modules[candidates[0]]
        if mod in matched:
            raise ValueError("H3 LoRA maps twice to " + name)
        if getattr(mod, "in_features", a.shape[1]) != a.shape[1] or getattr(mod, "out_features", b.shape[0]) != b.shape[0]:
            raise ValueError("H3 LoRA module dimensions do not match: " + name)
        matched[mod] = (name, a, b)
    handles, invoked, device_factors = [], set(), {}
    stats={"modules":len(matched),"staging_ms":0.,"uploads":0,"calls":0}
    def factors_for(device,dtype):
        signature=(torch.device(device),dtype)
        if signature not in device_factors:
            began=perf_counter()
            device_factors[signature]=stage_lora_factors(pairs,*signature)
            stats["uploads"]+=1
            stats["staging_ms"]+=(perf_counter()-began)*1000
        return device_factors[signature]
    try:
        if device is not None and dtype is not None:
            factors_for(device,dtype)
        for mod, (name, a, b) in matched.items():
            def hook(m, args, output, name=name, a=a, b=b):
                if not args or not isinstance(args[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                    raise RuntimeError("H3 LoRA did not receive linear tensors: " + name)
                x = args[0]
                da, db = factors_for(x.device,x.dtype)[name]
                invoked.add(name)
                stats["calls"]+=1
                return output + (F.linear(F.linear(x, da), db) * scale).to(output.dtype)
            handles.append(mod.register_forward_hook(hook))
        yield stats
        missed = set(pairs) - invoked
        if missed:
            raise RuntimeError("H3 LoRA bypassed by runtime: " + ", ".join(sorted(missed)))
    finally:
        for handle in handles:
            handle.remove()


def sink_vector(key_path):
    from safetensors import safe_open
    import folder_paths
    paths = [Path(key_path).parent / "h3_qwen32b_token0_sink.safetensors"]
    for root in folder_paths.get_folder_paths("custom_nodes"):
        paths.extend(Path(root).glob("*/keys/h3_qwen32b_token0_sink.safetensors"))
    for path in paths:
        if path.is_file():
            with safe_open(str(path), framework="pt", device="cpu") as f:
                value = f.get_tensor("token0_sink").float().reshape(-1)
            if value.numel() != TARGET:
                raise ValueError("Invalid H3 token0 sink shape")
            return value
    raise FileNotFoundError("H3 token0 sink missing. Install ComfyUI-H3-Text-Encoders or place h3_qwen32b_token0_sink.safetensors beside the key, or disable sink injection.")


class H3Adapter:
    def __init__(self, key, strength=1., lora_strength=1., inject_sink=True):
        self.key = key
        self.strength = float(strength)
        self.lora_strength = float(lora_strength)
        self.sink = sink_vector(key.path) if inject_sink else None

    def conditioning(self, runtime, tokens, device, patcher):
        selection = tokens.get(SELECTION)
        if not selection:
            raise ValueError("H3 conditioning requires tokens from the patched Qwen4 CLIP")
        if runtime.config.hidden_size != HIDDEN or len(runtime.transformer.layers) != LAYERS[-1]:
            raise ValueError("H3 v5 requires Qwen4-35B-A3B (40 layers, hidden size 2048)")
        features = runtime.extract_conditioning_layers(
            tokens, LAYERS, device, patcher, self.key.pairs,
            self.key.lora_scale * self.lora_strength)
        idx = torch.tensor(selection, dtype=torch.long)
        began=perf_counter()
        x = torch.cat([features[i].index_select(1, idx) for i in LAYERS], dim=-1)
        mapped = self.key.project(x, self.strength)
        LOG.info("Qwen4 H3 CPU projection: %d target tokens in %.3fs",
                 len(selection),perf_counter()-began)
        if self.sink is not None and self.strength > 0 and mapped.shape[1] >= 2:
            if mapped[:, 0].square().mean().sqrt().item() < 50:
                mapped[:, 0] = self.sink
        pooled = torch.zeros((1, TARGET), dtype=mapped.dtype)
        tags = torch.ones((1, mapped.shape[1]), dtype=torch.long)
        return mapped, pooled, {"minimax_token_tags": tags}
