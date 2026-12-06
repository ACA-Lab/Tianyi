"""Reconstruct nine video frames with Pruna's pruned LTX-2.3 decoder."""

import torch
from diffusers.models.autoencoders import AutoencoderKLLTX2Video
from patch_diffusers import patch_pruna_ltx2_decoder

from tianyi.models.video_vae import main

SIZE = (448, 256)


def load_model(*, device="cuda"):
    patch_pruna_ltx2_decoder()
    model, info = AutoencoderKLLTX2Video.from_pretrained(
        "PrunaAI/PrunaVAED",
        revision="4baacd7ef66a6131439542c1f05872afe042e128",
        subfolder="vae",
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
    )
    mismatches = {k: v for k, v in info.items() if v}
    if mismatches:
        raise ValueError(
            f"PrunaVAED checkpoint does not match the pruned decoder: {mismatches}"
        )
    model.disable_tiling()
    return model.to(device).eval()


@torch.inference_mode()
def reconstruct(model, frames):
    pixels = (
        torch.from_numpy(frames)
        .permute(3, 0, 1, 2)[None]
        .to(next(model.parameters()).device, dtype=torch.bfloat16)
        / 127.5
        - 1
    )
    latent = model.encode(pixels, return_dict=False)[0].mode()
    restored = model.decode(latent, return_dict=False)[0][0].permute(1, 2, 3, 0)
    return ((restored.clamp(-1, 1).float() + 1) * 127.5).cpu().numpy()


if __name__ == "__main__":
    main(load_model, reconstruct, SIZE)
