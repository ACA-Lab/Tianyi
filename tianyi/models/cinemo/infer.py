"""Animate a reference frame with Cinemo's DCT-conditioned diffusion sampler."""

import json
from copy import deepcopy
from pathlib import Path

import torch
from animation import prepare_image
from datasets import video_transforms
from diffusers import AutoencoderKLTemporalDecoder, DDIMScheduler
from huggingface_hub import snapshot_download
from models.unet import UNet3DConditionModel
from pipeline_videogen import VideoGenPipeline
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer
from utils import dct_low_pass_filter, exchanged_mixed_dct_freq

from tianyi.models.video_diffusion import read_requests, write_video


@torch.no_grad()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = snapshot_download(**config["checkpoint"])
    options = config["sampling"]
    content_vae = AutoencoderKLTemporalDecoder.from_pretrained(
        model, subfolder="vae_temporal_decoder", torch_dtype=torch.float64
    ).to("cuda")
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
    ).to("cuda")
    transform = video_transforms.Compose(
        [
            video_transforms.ToTensorVideo(),
            video_transforms.SDXLCenterCrop((options["height"], options["width"])),
            transforms.Normalize([0.5] * 3, [0.5] * 3, inplace=True),
        ]
    )
    for row in requests:
        torch.manual_seed(row["seed"])
        content = prepare_image(
            row["image"], content_vae, transform, "cuda", dtype=torch.float64
        )
        repeated = content.repeat(1, 1, options["video_length"], 1, 1)
        noise = torch.randn(repeated.shape, device="cpu").cuda()
        noised = scheduler.add_noise(
            repeated, noise, torch.tensor([975], device="cuda")
        )
        # The A100 run evaluated the author's DCT on CPU at the original input dtypes after cuFFT failed.
        low_pass = dct_low_pass_filter(dct_coefficients=content, percentage=0.23)
        latents = exchanged_mixed_dct_freq(
            noise.cpu(), noised.cpu(), low_pass.cpu()
        ).to("cuda", torch.float16)
        result = pipe(
            row["prompt"], base_content=content.half(), latents=latents, **options
        )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(result.video[0].cpu().numpy(), output, fps=8)


if __name__ == "__main__":
    main()
