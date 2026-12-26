"""Generate Hummingbird T2V clips on MetaX C500."""

import importlib.util
import sys
from pathlib import Path

import torch
from diffusers import utils as diffusers_utils
from transformers import utils as transformers_utils
from transformers.utils import import_utils


def video_writer():
    name = "torchvision.io.hummingbird_video"
    source = Path("/opt/tianyi/hummingbird/torchvision_video.py")
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.write_video


def masked_attention(module, args, kwargs):
    # Keep the causal mask on the explicit FP16 attention path.
    kwargs["need_weights"] = True
    return args, kwargs


def main():
    diffusers_utils.is_flash_attn_available = lambda: False
    transformers_utils.is_flash_attn_2_available = lambda: False
    import_utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.amd_hummingbird_t2v import infer

    native_load = infer.load_model

    def load_model(revision):
        pipe = native_load(revision).to(device="cuda", dtype=torch.float16)
        for layer in pipe.text_encoder.modules():
            if isinstance(layer, torch.nn.MultiheadAttention):
                layer.register_forward_pre_hook(masked_attention, with_kwargs=True)
        return pipe

    infer.load_model = load_model
    infer.write_video = video_writer()
    infer.main()


if __name__ == "__main__":
    main()
