"""Animate a reference image with Wan2.1 I2V 14B 480P on MLU590."""

from pathlib import Path

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def prepare_vae(vae, checkpoint):
    from diffusers import AutoencoderKLWan

    reference = (
        AutoencoderKLWan.from_pretrained(
            checkpoint,
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        .eval()
        .encoder
    )
    encode = vae.encoder.forward

    def forward(x, feat_cache=None, feat_idx=None, **kwargs):
        if x.size(2) != 1:
            return encode(x, feat_cache=feat_cache, feat_idx=feat_idx, **kwargs)

        # The first frame seeds the causal convolution cache for later chunks.
        with torch.autocast("cpu", enabled=False):
            first = reference(
                x.cpu().contiguous(), feat_cache=feat_cache, feat_idx=feat_idx, **kwargs
            )
        for i, feature in enumerate(feat_cache):
            if torch.is_tensor(feature):
                feat_cache[i] = feature.to(x.device)
        return first.to(x.device)

    vae.encoder.forward = forward


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.wan_image_to_video import run_cli

    torch.set_num_threads(8)
    config = (
        Path(__file__).resolve().parents[3] / "models/wan21_i2v_14b_480p/config.json"
    )
    run_cli(config, __doc__, device="mlu:0", prepare_vae=prepare_vae)
