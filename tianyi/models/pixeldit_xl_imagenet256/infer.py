"""Sample 256 × 256 ImageNet classes with NVIDIA PixelDiT-XL."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
import yaml
from c2i.src.diffusion import FlowDPMSolverSampler, LinearScheduler, simple_guidance_fn
from huggingface_hub import hf_hub_download
from PIL import Image
from pixdit_core.pixeldit_c2i import PixDiT

from tianyi.models.imagenet_sampling import main as sample_classes


def load_model(*, device="cuda"):
    config = yaml.safe_load(
        Path("/opt/tianyi/pixeldit/c2i/configs/pix256_xl.yaml").read_text()
    )
    torch.manual_seed(1000)
    model = PixDiT(**config["model"]["denoiser"]["init_args"])
    path = hf_hub_download(
        "nvidia/PixelDiT-ImageNet",
        "imagenet256_pixeldit_xl_epoch320.ckpt",
        revision="6584a95df021dd65e9e9257f671334c7bf1e4794",
    )
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)[
        "state_dict"
    ]
    model.load_state_dict(
        {
            k.removeprefix("ema_denoiser."): v
            for k, v in state.items()
            if k.startswith("ema_denoiser.")
        }
    )
    model.to(device).eval().requires_grad_(False)
    if device == "cuda":
        model.compile()
    sampler = FlowDPMSolverSampler(
        scheduler=LinearScheduler(),
        guidance_fn=simple_guidance_fn,
        num_steps=100,
        timeshift=1.0,
        guidance=2.75,
        guidance_interval_min=0.1,
        guidance_interval_max=0.9,
        w_scheduler=LinearScheduler(),
    )
    shape = config["data"]["pred_dataset"]["init_args"]["latent_shape"]
    return model, sampler, config["model"]["num_classes"], shape


@torch.inference_mode()
def generate(model, sampler, num_classes, shape, *, label, seed, device="cuda"):
    noise = torch.randn(
        shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32
    )
    condition = torch.tensor([label], dtype=torch.long, device=device)
    null = torch.tensor([num_classes], dtype=torch.long, device=device)
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device == "cuda"
        else nullcontext()
    )
    with autocast:
        image = sampler(model, noise[None].to(device), condition, null)
        pixels = ((image + 1) * 127.5 + 0.5).clamp_(0, 255).to(torch.uint8)
        rgb = pixels[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(rgb)


def main(device="cuda"):
    sample_classes(
        partial(load_model, device=device),
        partial(generate, device=device),
        __doc__,
        save=Image.Image.save,
    )


if __name__ == "__main__":
    main()
