"""Sample DiP's class-conditioned 256-pixel ImageNet checkpoint."""

import json
from functools import partial
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from src.diffusion.base.guidance import simple_guidance_fn
from src.diffusion.flow_matching.sampling import EulerSampler, ode_step_fn
from src.diffusion.flow_matching.scheduling import LinearScheduler
from src.models.autoencoder.base import fp2uint8
from src.models.autoencoder.pixel import PixelAE
from src.models.transformer.dip import DiP

from tianyi.models.imagenet_sampling import main as sample_classes


def load_model(*, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    path = hf_hub_download(**config["model"])
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    ema = {
        name.removeprefix("ema_denoiser."): tensor
        for name, tensor in checkpoint["state_dict"].items()
        if name.startswith("ema_denoiser.")
    }
    model = DiP(**config["architecture"])
    model.load_state_dict(ema, strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    sampler = EulerSampler(
        scheduler=LinearScheduler(),
        w_scheduler=LinearScheduler(),
        guidance_fn=simple_guidance_fn,
        step_fn=ode_step_fn,
        **config["sampling"],
    )
    return model, sampler, PixelAE(scale=1.0)


@torch.inference_mode()
def generate(model, sampler, decoder, *, label, seed, device="cuda"):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((1, 3, 256, 256), generator=generator, dtype=torch.float32).to(
        device
    )
    condition = torch.tensor([label], device=device, dtype=torch.long)
    unconditional = torch.tensor([1000], device=device, dtype=torch.long)
    sample = sampler(model, noise, condition, unconditional)
    return fp2uint8(decoder.decode(sample).float())[0].permute(1, 2, 0).cpu().numpy()


def save(image, output):
    Image.fromarray(image).save(output)


def main(device="cuda"):
    sample_classes(
        partial(load_model, device=device),
        partial(generate, device=device),
        __doc__,
        save=save,
    )


if __name__ == "__main__":
    main()
