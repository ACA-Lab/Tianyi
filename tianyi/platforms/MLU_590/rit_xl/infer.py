"""Sample ImageNet classes with RiT-XL/16 on MLU590."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rae_decoder
import torch
from denoiser import Denoiser
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoConfig

from tianyi.models.imagenet_sampling import main as sample_classes
from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
MODEL_CONFIG = Path(__file__).resolve().parents[3] / "models/rit_xl/config.json"


def load_model():
    config = json.loads(MODEL_CONFIG.read_text())
    args = SimpleNamespace(rae_input_size=16, **config["sampling"])
    model = Denoiser(args, latent_dim=384)
    checkpoint = torch.load(
        hf_hub_download(**config["checkpoint"]),
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_ema1"])
    del checkpoint
    model.to(DEVICE).eval()

    source = Path(rae_decoder.__file__).parent
    decoder_config = AutoConfig.from_pretrained(source / "decoder_config/dinov2_small")
    decoder_config.hidden_size = 384
    decoder_config.patch_size = 16
    decoder_config.image_size = 256
    decoder = rae_decoder.GeneralDecoder(decoder_config, num_patches=256)
    decoder.load_state_dict(
        torch.load(hf_hub_download(**config["decoder"]), map_location="cpu")
    )
    decoder.to(DEVICE).eval()
    stats = torch.load(
        source / "stats/RAE_DINOv2_small/normalization_stats.pt", map_location="cpu"
    )
    return model, decoder, {name: stats[name].to(DEVICE) for name in ("mean", "var")}


@torch.no_grad()
def generate(model, decoder, stats, *, label, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    latent = model.generate(torch.tensor([label], device=DEVICE))
    latent = latent * torch.sqrt(stats["var"] + 1e-5) + stats["mean"]
    logits = decoder(latent.flatten(2).transpose(1, 2)).logits
    image = decoder.unpatchify(logits)
    mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rgb = (image * std + mean)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    return Image.fromarray(rgb.round().astype(np.uint8))


if __name__ == "__main__":
    set_precision()
    sample_classes(load_model, generate, __doc__, save=Image.Image.save)
