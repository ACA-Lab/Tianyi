"""Apply the pose VAE cache and LTXV attention settings inside ComfyUI."""

import hashlib
import os
from pathlib import Path

from safetensors.torch import load_file

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.scaled_ltxv_fp16.server import (
    install_attention,
    install_embeddings,
    install_rms_norm,
)


def encode_pose(self, vae, pixels):
    digest = hashlib.sha256(pixels.cpu().contiguous().numpy()).hexdigest()
    path = Path(os.environ["TIANYI_POSE_LATENTS"]) / f"{digest}.safetensors"
    latent = load_file(path)["samples"].to(
        vae.output_device, dtype=vae.vae_output_dtype()
    )
    return ({"samples": latent},)


def pose_noise(seed, count, offset):
    values, offset = normal_noise(seed, count, offset)
    # PyTorch 2.6 returns positive zero when the Box-Muller radius vanishes.
    values[values == 0] = 0.0
    return values, offset


def prepare():
    import nodes
    from comfy.ldm.lightricks import model

    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    nodes.VAEEncode.encode = encode_pose
    install_embeddings(model, inner_dim=4096)
    install_attention(shape=(32, 1800, 128), tile=64)
    install_rms_norm()
    install_sampler(pose_noise, name="sample_euler_ancestral")


if __name__ == "__main__":
    run(prepare)
