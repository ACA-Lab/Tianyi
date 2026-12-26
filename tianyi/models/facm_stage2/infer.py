"""Generate a class-conditioned ImageNet image with the 100-epoch stage-two FACM."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from ldit.model_manager import ModelManager
from PIL import Image
from sampler import consistency_model_sampler

from tianyi.models.imagenet_sampling import main as sample_classes


def load_model(*, device):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    root = Path(
        snapshot_download(
            "Peterande/FACM",
            revision="b7b5fee6d3f43347883d0fe6f9f357e3068375b8",
            allow_patterns=[
                "100ep-stg2.pt",
                "latents_stats.pt",
                "vavae-imagenet256-f16d32-dinov2.pt",
            ],
        )
    )
    manager = ModelManager("/opt/tianyi/facm/ldit/lightningdit.yaml")
    manager.config.ckpt_path = str(root / "vavae-imagenet256-f16d32-dinov2.pt")
    vae, model = manager.load_both(num_classes=1000)
    for block in model.blocks:
        block.attn.fused_attn = True
    checkpoint = torch.load(
        root / "100ep-stg2.pt", weights_only=False, map_location="cpu"
    )
    model.load_state_dict(checkpoint["ema"])
    stats = torch.load(
        root / "latents_stats.pt", weights_only=False, map_location="cpu"
    )
    return (
        model.to(device).eval(),
        vae,
        stats["mean"].to(device),
        stats["std"].to(device),
    )


@torch.inference_mode()
def generate(model, vae, mean, std, *, label, seed, device):
    torch.manual_seed(seed)
    getattr(torch, device).manual_seed_all(seed)
    np.random.seed(seed)
    noise = torch.randn(1, 32, 16, 16, device=device)
    labels = torch.tensor([label], device=device)
    latent = consistency_model_sampler(
        model, noise, labels, num_steps=2, cfg_scale=1.0, guidance_low=0.125
    )
    pixels = (
        vae.decode_to_images((latent * std + mean).float())
        .clamp(-1, 1)
        .to(latent.dtype)
    )
    rgb = ((pixels[0] + 1) / 2).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((rgb * 255).round().astype(np.uint8))


def main(device="cuda"):
    sample_classes(
        partial(load_model, device=device),
        partial(generate, device=device),
        __doc__,
        save=Image.Image.save,
    )


if __name__ == "__main__":
    main()
