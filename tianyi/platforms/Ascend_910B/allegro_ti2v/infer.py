"""Animate a first frame with Allegro TI2V on one Ascend 910B."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from allegro.models.transformers import block
from allegro.pipelines import pipeline_allegro_ti2v
from diffusers.models.autoencoders import vae
from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler

from tianyi.models.allegro_ti2v import infer
from tianyi.platforms.Ascend_910B.allegro_video import draw, flash_attention
from tianyi.platforms.Ascend_910B.device import use_fp32


def main():
    use_fp32()
    attention = SimpleNamespace(
        pad=block.F.pad, scaled_dot_product_attention=flash_attention
    )
    # Latent initialization, VAE sampling and the Euler steps share one noise stream.
    with (
        patch.object(block, "F", attention),
        patch.object(block, "sdpa_kernel", nullcontext),
        patch.object(pipeline_allegro_ti2v, "randn_tensor", draw),
        patch.object(vae, "randn_tensor", draw),
        patch.object(euler, "randn_tensor", draw),
    ):
        infer.main("npu:0", offload=False, generator_device="cpu")


if __name__ == "__main__":
    main()
