"""Animate a reference frame on MLU590 with Cinemo's DCT conditioning."""

import json
from copy import deepcopy
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def condition(row, vae, transform, scheduler, length):
    from animation import prepare_image
    from utils import dct_low_pass_filter, exchanged_mixed_dct_freq

    torch.manual_seed(row["seed"])
    # MLU cannot draw the FP64 posterior. Leave the CPU stream for DDIM noise untouched.
    with torch.random.fork_rng(devices=[]):
        content = prepare_image(
            row["image"], vae, transform, "cpu", dtype=torch.float64
        )
    repeated = content.repeat(1, 1, length, 1, 1)
    noise = torch.randn(repeated.shape, device="cpu")
    noised = scheduler.add_noise(repeated, noise, torch.tensor([975]))
    low_pass = dct_low_pass_filter(dct_coefficients=content, percentage=0.23)
    latents = exchanged_mixed_dct_freq(noise, noised, low_pass)
    return content.half().to("mlu:0"), latents.half().to("mlu:0")


@torch.no_grad()
def main():
    prepare_runtime()
    from datasets import video_transforms
    from diffusers import AutoencoderKLTemporalDecoder, DDIMScheduler
    from huggingface_hub import snapshot_download
    from models.unet import UNet3DConditionModel
    from pipeline_videogen import VideoGenPipeline
    from torchvision import transforms
    from transformers import CLIPTextModel, CLIPTokenizer

    requests = read_requests(__doc__, image_conditioned=True)
    path = Path(__file__).resolve().parents[3] / "models/cinemo/config.json"
    config = json.loads(path.read_text())
    model = snapshot_download(**config["checkpoint"])
    options = config["sampling"]
    torch.manual_seed(42)
    content_vae = AutoencoderKLTemporalDecoder.from_pretrained(
        model, subfolder="vae_temporal_decoder", torch_dtype=torch.float64
    ).eval()
    scheduler = DDIMScheduler.from_pretrained(
        model, subfolder="scheduler", **config["scheduler"]
    )
    pipe = VideoGenPipeline(
        vae=deepcopy(content_vae).half().eval(),
        text_encoder=CLIPTextModel.from_pretrained(
            model, subfolder="text_encoder", torch_dtype=torch.float16
        ).eval(),
        tokenizer=CLIPTokenizer.from_pretrained(model, subfolder="tokenizer"),
        scheduler=scheduler,
        unet=UNet3DConditionModel.from_pretrained(model, subfolder="unet")
        .half()
        .eval(),
    ).to("mlu:0")
    transform = video_transforms.Compose(
        [
            video_transforms.ToTensorVideo(),
            video_transforms.SDXLCenterCrop((options["height"], options["width"])),
            transforms.Normalize([0.5] * 3, [0.5] * 3, inplace=True),
        ]
    )
    for row in requests:
        content, latents = condition(
            row, content_vae, transform, scheduler, options["video_length"]
        )
        result = pipe(row["prompt"], base_content=content, latents=latents, **options)
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(result.video[0].cpu().numpy(), output, fps=8)


if __name__ == "__main__":
    main()
