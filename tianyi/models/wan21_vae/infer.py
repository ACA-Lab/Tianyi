"""Reconstruct nine RGB frames with the original Wan 2.1 video VAE."""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.video_vae import main

SIZE = (256, 256)


def load_model(*, device="cuda", vae_class=None):
    if vae_class is None:
        from comfy.ldm.wan.vae import WanVAE

        vae_class = WanVAE

    checkpoint = hf_hub_download(
        "wangkanai/wan21-vae",
        "vae/wan/wan21-vae.safetensors",
        revision="c8df74e1c6566116f0c060a2d0136847ccc49b6f",
    )
    model = vae_class(
        dim=96,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        image_channels=3,
        conv_out_channels=3,
        dropout=0.0,
    )
    model.load_state_dict(load_file(checkpoint), strict=True)
    return model.eval().to(device, dtype=torch.float32)


@torch.inference_mode()
def reconstruct(model, frames):
    pixels = (
        torch.from_numpy(frames)
        .permute(3, 0, 1, 2)[None]
        .to(next(model.parameters()).device, dtype=torch.float32)
        / 127.5
        - 1
    )
    restored = model.decode(model.encode(pixels))
    return restored[0].permute(1, 2, 3, 0).add(1).mul(127.5).clamp(0, 255).cpu().numpy()


if __name__ == "__main__":
    main(load_model, reconstruct, SIZE)
