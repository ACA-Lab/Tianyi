"""Generate ImageNet images with RiT-XL/16 and its DINOv2 representation decoder."""

import argparse
import json
from math import isqrt
from pathlib import Path

import cv2
import numpy as np
import rae
import torch
from denoiser import Denoiser
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.imagenet_sampling import main


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = Path(rae.__file__).parent
    encoder = snapshot_download(
        **config["encoder"],
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
    )
    decoder = (
        rae.RAE(
            encoder_config_path=encoder,
            decoder_config_path=str(source / "decoder_config/dinov2_small"),
            pretrained_decoder_path=hf_hub_download(**config["decoder"]),
            normalization_stat_path=source
            / "stats/RAE_DINOv2_small/normalization_stats.pt",
            rae_normalize=True,
        )
        .to(device)
        .eval()
    )

    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(
            hf_hub_download(**config["checkpoint"]),
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
    args = checkpoint["args"]
    vars(args).update(config["sampling"])
    args.rae_input_size = isqrt(decoder.num_tokens)
    model = Denoiser(args, latent_dim=decoder.latent_dim)
    model.load_state_dict(checkpoint["model_ema1"])
    if torch.device(device).type == "cuda":
        torch.backends.cudnn.benchmark = True
    return model.to(device).eval(), decoder


@torch.no_grad()
def generate(model, decoder, *, label, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    features = model.generate(
        torch.tensor([label], device=next(model.parameters()).device)
    )
    rgb = decoder.decode(features)[0].permute(1, 2, 0).cpu().numpy()
    return np.rint(np.clip(rgb * 255, 0, 255)).astype(np.uint8)


def save(rgb, path):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")


if __name__ == "__main__":
    main(load_model, generate, __doc__, save=save)
