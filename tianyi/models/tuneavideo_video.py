"""Generate a clip with the Tune-A-Video temporal UNet and PNDM."""

import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, PNDMScheduler
from huggingface_hub import snapshot_download
from transformers import CLIPTextModel, CLIPTokenizer
from tuneavideo.models.unet import UNet3DConditionModel
from tuneavideo.pipelines.pipeline_tuneavideo import TuneAVideoPipeline

from tianyi.models.video_diffusion import read_requests, write_rounded_video


def load_pipeline(config, *, device="cuda:0"):
    weights = Path(snapshot_download(**config["checkpoint"]))
    unet = UNet3DConditionModel.from_pretrained(
        weights / "unet", torch_dtype=torch.float16, **config.get("unet_blocks", {})
    )
    return TuneAVideoPipeline(
        unet=unet,
        vae=AutoencoderKL.from_pretrained(weights / "vae", torch_dtype=torch.float16),
        text_encoder=CLIPTextModel.from_pretrained(
            weights / "text_encoder", torch_dtype=torch.float16
        ),
        tokenizer=CLIPTokenizer.from_pretrained(weights / "tokenizer"),
        scheduler=PNDMScheduler.from_pretrained(weights / "scheduler"),
    ).to(device)


@torch.inference_mode()
def generate(config_path, *, device="cuda:0", initial_noise=None):
    requests = read_requests(__doc__)
    config = json.loads(config_path.read_text())
    pipe = load_pipeline(config, device=device)
    for row in requests:
        generator = torch.Generator(device).manual_seed(row["seed"])
        sampling = config["sampling"].copy()
        if initial_noise is not None:
            sampling["latents"] = initial_noise(pipe, sampling, generator)
        video = pipe(row["prompt"], generator=generator, **sampling).videos[0]
        frames = np.asarray(video, dtype=np.float32).transpose(1, 2, 3, 0)
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_rounded_video(frames, output, config["fps"])
