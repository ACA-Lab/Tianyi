"""Generate ImageNet classes with the 700M Spectral Forcing checkpoint and first EMA."""

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from denoiser import Denoiser
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.imagenet_sampling import main as sample_classes


def load_model(*, device="cuda"):
    torch.set_num_threads(4)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = Denoiser(SimpleNamespace(**config["denoiser"]))
    checkpoint = torch.load(
        hf_hub_download(**config["checkpoint"]), map_location="cpu", weights_only=False
    )
    # Buffers come from the model state. Only trainable weights have an EMA.
    state = checkpoint["model"].copy()
    for name, _ in model.named_parameters():
        state[name] = checkpoint["model_ema1"][name]
    model.load_state_dict(state)
    return (model.to(device).eval(),)


@torch.inference_mode()
def generate(model, *, label, seed, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        image = model.generate(torch.tensor([label], dtype=torch.long, device=device))
    pixels = ((image[0].float().clamp(-1, 1) + 1) / 2 * 255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def main(device="cuda"):
    sample_classes(
        partial(load_model, device=device),
        partial(generate, device=device),
        __doc__,
        save=Image.Image.save,
    )


if __name__ == "__main__":
    main()
