"""Generate 33-frame FastHunyuan clips on MetaX C500."""

import json
import os
from importlib import import_module
from pathlib import Path

import torch
from diffusers.utils import import_utils
from huggingface_hub import snapshot_download
from transformers import utils
from transformers.utils import import_utils as transformers_imports

from tianyi.models.fast_hunyuan import infer
from tianyi.models.hunyuan_native import generate_clips
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500._philox import a100_fp16_normal4


def configure(_model):
    from hyvideo.diffusion.pipelines import pipeline_hunyuan_video as pipeline

    randn = pipeline.randn_tensor

    def initial_noise(shape, *, generator, **kwargs):
        rng = generator[0] if isinstance(generator, list) else generator
        offset = rng.get_offset()
        # Advance the native generator and reproduce the A100 latent layout.
        native = randn(shape, generator=generator, **kwargs)
        noise = a100_fp16_normal4(rng.initial_seed(), offset, shape)
        return torch.from_numpy(noise).to(native.device)

    pipeline.randn_tensor = initial_noise


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    root = Path(snapshot_download(**config["checkpoint"]))
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if import_utils.is_flash_attn_available():
        interface = import_module("flash_attn.flash_attn_interface")
        bindings = ("_wrapped_flash_attn_forward", "_wrapped_flash_attn_backward")
        if not all(hasattr(interface, name) for name in bindings):
            import_utils._flash_attn_available = False
            transformers_imports.is_flash_attn_2_available = lambda: False
            utils.is_flash_attn_2_available = (
                transformers_imports.is_flash_attn_2_available
            )
    generate_clips(
        root, config["sampling"], requests, config["fps"], configure=configure
    )


if __name__ == "__main__":
    main()
