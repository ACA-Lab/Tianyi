"""Generate images with the Technically Color LoRA on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def install_rotary():
    from diffusers.models.transformers import transformer_z_image as zimage

    from tianyi.platforms.MLU_590.z_image_rope import attention_call

    lookup = zimage.RopeEmbedder.__call__

    def real_pairs(self, ids):
        # Index the complex table on CPU and rotate the real pairs on MLU.
        frequencies = lookup(self, ids.cpu())
        return torch.view_as_real(frequencies).to(ids.device)

    zimage.RopeEmbedder.__call__ = real_pairs
    zimage.ZSingleStreamAttnProcessor.__call__ = attention_call


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.platforms.MLU_590.z_image_lora import load_pipeline

    run_cli(
        partial(
            load_pipeline,
            adapter_name="pixel_art",
            low_cpu_mem_usage=True,
            rotary=install_rotary,
            threads=4,
        ),
        Path(__file__).resolve().parents[3]
        / "models/z_image_turbo_technically_color/config.json",
        __doc__,
    )
