"""Animate an image with the SVD-XT 1.1 ONNX checkpoint on one MLU590."""

import json
import math
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.stable_video_diffusion_xt_tensorrt.unet import VideoUNet

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/stable_video_diffusion_xt_tensorrt/config.json"
)


def encode_image(image, processor, features, encoder):
    from diffusers.pipelines.stable_video_diffusion.pipeline_stable_video_diffusion import (
        _resize_with_antialiasing,
    )

    pixels = processor.numpy_to_pt(processor.pil_to_numpy(image))
    resized = _resize_with_antialiasing(pixels * 2 - 1, (224, 224))
    batch = features(
        images=(resized + 1) / 2,
        do_normalize=True,
        do_center_crop=False,
        do_resize=False,
        do_rescale=False,
        return_tensors="pt",
    )
    embeddings = encoder(batch.pixel_values.to("mlu")).image_embeds.unsqueeze(1)
    return torch.cat([torch.zeros_like(embeddings), embeddings])


def denoise(unet, scheduler, latents, condition, embeddings, config):
    dtype = embeddings.dtype
    time_ids = [
        config["conditioning_fps"] - 1,
        config["motion_bucket_id"],
        config["noise_aug_strength"],
    ]
    time_ids = torch.tensor([time_ids, time_ids], dtype=dtype, device="mlu")
    scheduler.set_timesteps(config["denoising_steps"], device="mlu")
    latents = latents * scheduler.init_noise_sigma
    guidance = torch.linspace(
        config["min_guidance_scale"], config["max_guidance_scale"], latents.size(1)
    )
    guidance = guidance.to(latents).view(1, -1, 1, 1, 1)
    for step in scheduler.timesteps:
        sample = scheduler.scale_model_input(torch.cat([latents, latents]), step)
        sample = torch.cat([sample, condition], dim=2)
        uncond, cond = unet(sample, step, embeddings, time_ids).chunk(2)
        prediction = uncond + guidance * (cond - uncond)
        latents = scheduler.step(prediction, step, latents).prev_sample
    return latents


def decode(vae, latents, processor, chunk_size):
    vae.half()
    scaled = (1 / 0.18215) * latents.flatten(0, 1)
    frames = [vae.decode(x, num_frames=len(x)).sample for x in scaled.split(chunk_size)]
    return processor.postprocess(torch.cat(frames).float(), output_type="pil")


def prepare_latents(image, seed, processor, vae, dtype, config):
    pixels = processor.preprocess(
        image, height=config["height"], width=config["width"]
    ).to("mlu")

    # Reference augmentation and video latents are consecutive draws from one seed.
    noise, offset = normal_noise(seed, pixels.numel())
    pixels = pixels + config["noise_aug_strength"] * torch.from_numpy(noise).reshape_as(
        pixels
    ).to(pixels)
    ref = vae.encode(pixels).latent_dist.mode()
    condition = torch.cat([torch.zeros_like(ref), ref]).to(dtype)
    frames = 25
    condition = condition.unsqueeze(1).repeat(1, frames, 1, 1, 1)
    shape = (1, frames, *ref.shape[1:])
    noise, _ = normal_noise(seed, math.prod(shape), offset)
    latents = torch.from_numpy(noise).reshape(shape).to(dtype).to("mlu")
    return latents, condition


def main():
    requests = read_requests(__doc__, image_only=True)
    prepare_runtime()
    sys.modules["bitsandbytes"] = None
    sys.modules["peft"] = None
    from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler
    from diffusers.image_processor import VaeImageProcessor
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    config = json.loads(CONFIG.read_text())
    base = Path(download_files(**config["base"]))
    # ONNX reads the external tensors next to model.onnx as regular files.
    checkpoint = (
        Path(torch.hub.get_dir()) / "svd-xt-1.1" / config["checkpoint"]["revision"]
    )
    snapshot_download(**config["checkpoint"], local_dir=checkpoint)
    features = CLIPImageProcessor.from_pretrained(base / "feature_extractor")
    encoder = CLIPVisionModelWithProjection.from_pretrained(base / "image_encoder").to(
        "mlu"
    )
    vae = AutoencoderKLTemporalDecoder.from_pretrained(base / "vae").to("mlu")
    processor = VaeImageProcessor(vae_scale_factor=8)
    scheduler = EulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
    unet = VideoUNet(checkpoint / "unet-temp.opt")
    for row in requests:
        with Image.open(row["image"]) as source:
            image = source.convert("RGB").resize((config["width"], config["height"]))
        with torch.inference_mode():
            with torch.autocast("mlu", dtype=torch.float16):
                embeddings = encode_image(image, processor, features, encoder)
                latents, condition = prepare_latents(
                    image, row["seed"], processor, vae, embeddings.dtype, config
                )
                latents = denoise(
                    unet, scheduler, latents, condition, embeddings, config
                )
            # Match the demo's FP16 VAE decode outside the denoising autocast scope.
            frames = decode(vae, latents, processor, config["decode_chunk_size"])
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, output, config["output_fps"])


if __name__ == "__main__":
    main()
