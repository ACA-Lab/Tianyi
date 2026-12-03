"""Sample 256 × 256 ImageNet classes with NVIDIA PixelDiT-XL."""

from pathlib import Path

import torch
import yaml
from c2i.src.diffusion import FlowDPMSolverSampler, LinearScheduler, simple_guidance_fn
from c2i.src.lightning import LabelConditioner, fp2uint8
from huggingface_hub import hf_hub_download
from PIL import Image
from pixdit_core.pixeldit_c2i import PixDiT

from tianyi.models.imagenet_sampling import main


def load_model():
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
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(
        {
            k.removeprefix("ema_denoiser."): v
            for k, v in state.items()
            if k.startswith("ema_denoiser.")
        }
    )
    model.cuda().eval().requires_grad_(False)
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
    return model, sampler, LabelConditioner(config["model"]["num_classes"]), shape


@torch.inference_mode()
def generate(model, sampler, conditioner, shape, *, label, seed):
    noise = torch.randn(
        shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32
    )
    condition, null = conditioner([label])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        image = sampler(model, noise[None].cuda(), condition, null)
        rgb = fp2uint8(image)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(rgb)


if __name__ == "__main__":
    main(load_model, generate, __doc__, save=Image.Image.save)
