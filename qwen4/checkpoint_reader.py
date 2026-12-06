"""Use ComfyUI's native AIMDO mmap reader for dynamic checkpoints.

Keep the safetensors reader interface used by the bundle and weight loader.
Do not catch invalid checkpoint errors or silently reload a malformed file.
"""
from contextlib import contextmanager
import logging

LOG=logging.getLogger("native_llm_api.qwen4.reader")


class _NativeReader:
    def __init__(self,tensors,metadata):
        self.tensors=tensors
        self._metadata=metadata or {}

    def keys(self):
        return self.tensors.keys()

    def metadata(self):
        return self._metadata

    def get_tensor(self,name):
        return self.tensors[name]

    def get_slice(self,name):
        # Our callers only inspect shapes, never request slices here.
        class Shape:
            def get_shape(inner):
                return list(self.tensors[name].shape)
        return Shape()


@contextmanager
def checkpoint_reader(path,dynamic=False):
    if dynamic:
        import comfy.memory_management as memory
        import comfy.utils as utils
        if getattr(memory,"aimdo_enabled",False) and callable(getattr(utils,"load_safetensors",None)):
            tensors,metadata=utils.load_torch_file(str(path),safe_load=True,return_metadata=True)
            LOG.info("Qwen4 checkpoint reader: native ComfyUI AIMDO mmap")
            yield _NativeReader(tensors,metadata)
            return
    from safetensors import safe_open
    with safe_open(str(path),framework="pt",device="cpu") as reader:
        yield reader
