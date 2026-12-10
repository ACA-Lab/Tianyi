"""Generate images with Z-Image-Turbo on MLU590."""

from functools import partialmethod
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/z_image_turbo/config.json"


def rotate_on_cpu(states, frequencies):
    pairs = states.cpu().float().reshape(*states.shape[:-1], -1, 2)
    rotated = torch.view_as_complex(pairs) * frequencies.unsqueeze(2)
    return torch.view_as_real(rotated).flatten(3).to(states.dtype).to(states.device)


def install_rotary():
    from diffusers.models.transformers import transformer_z_image

    from tianyi.platforms.MLU_590.z_image_rope import attention_call

    rope = transformer_z_image.RopeEmbedder
    original_lookup = rope.__call__

    def lookup(self, ids):
        return original_lookup(self, ids.cpu())

    rope.__call__ = lookup
    transformer_z_image.ZSingleStreamAttnProcessor.__call__ = partialmethod(
        attention_call, rotate=rotate_on_cpu
    )


def load_pipeline(config):
    from diffusers import ZImagePipeline
    from huggingface_hub import snapshot_download

    torch.mlu.set_device(0)
    torch.set_num_threads(4)
    set_precision()
    install_rotary()
    source = snapshot_download(**config["checkpoint"])
    pipe = ZImagePipeline.from_pretrained(
        source,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        local_files_only=True,
    )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
