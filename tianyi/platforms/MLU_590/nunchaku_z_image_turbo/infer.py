"""Generate with Nunchaku Z-Image-Turbo INT4 R128 on MLU590."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

from .ops import fused_forward, linear_forward, prepare_weights, rope_lookup

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/nunchaku_z_image_turbo/config.json"
)


def rope_hook(self, module, args, kwargs):
    pairs = kwargs.get("freqs_cis")
    if pairs is not None and (pairs.dtype != torch.float32 or pairs.shape[-1] != 2):
        raise ValueError("Expected FP32 real and imaginary rotary pairs")


def load_pipeline(config):
    from diffusers import ZImagePipeline
    from diffusers.models.transformers.transformer_z_image import RopeEmbedder
    from nunchaku.models.linear import SVDQW4A4Linear
    from nunchaku.models.transformers.transformer_zimage import (
        NunchakuZImageFusedModule,
        NunchakuZImageRopeHook,
        NunchakuZImageTransformer2DModel,
    )

    set_precision()
    torch.set_num_threads(4)
    RopeEmbedder.__call__ = rope_lookup
    NunchakuZImageRopeHook.__call__ = rope_hook
    NunchakuZImageFusedModule.forward = fused_forward
    SVDQW4A4Linear.forward = linear_forward

    weight = hf_hub_download(**config["transformer"])
    transformer = NunchakuZImageTransformer2DModel.from_pretrained(
        weight, torch_dtype=torch.bfloat16
    )
    pipe = ZImagePipeline.from_pretrained(
        snapshot_download(**config["base"]),
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
        local_files_only=True,
    )
    prepare_weights(transformer, SVDQW4A4Linear, NunchakuZImageFusedModule)
    return pipe.to("mlu")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
