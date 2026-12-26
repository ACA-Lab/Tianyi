"""Animate one image with the SVD-XT 1.1 TensorRT export on MetaX C500."""

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from diffusers import (
    AutoencoderKLTemporalDecoder,
    EulerDiscreteScheduler,
    StableVideoDiffusionPipeline,
)
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from tianyi.models.modelscope_files import download_files
from tianyi.models.stable_video_diffusion import resize_condition
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500.stable_video_diffusion_xt_tensorrt.graph import (
    TemporalUNet,
)

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/stable_video_diffusion_xt_tensorrt/config.json"
)
NUM_FRAMES = 25


def load_pipeline(config):
    base = download_files(**config["base"])
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    return StableVideoDiffusionPipeline(
        feature_extractor=CLIPImageProcessor.from_pretrained(
            base / "feature_extractor"
        ),
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(
            base / "image_encoder"
        ).to("cuda"),
        vae=AutoencoderKLTemporalDecoder.from_pretrained(base / "vae").to("cuda"),
        unet=TemporalUNet(checkpoint / "unet-temp.opt/model.onnx"),
        scheduler=EulerDiscreteScheduler.from_pretrained(base / "scheduler"),
    )


@torch.inference_mode()
def generate(pipe, image, seed, config):
    generator = torch.Generator("cuda").manual_seed(seed)
    height, width = config["height"], config["width"]
    strength = config["noise_aug_strength"]
    with torch.autocast("cuda", dtype=torch.float16):
        embeds = pipe._encode_image(image, "cuda", 1, True)
        pixels = pipe.image_processor.preprocess(image, height=height, width=width).to(
            "cuda"
        )
        noise = randn_tensor(
            pixels.shape, generator=generator, device=pixels.device, dtype=pixels.dtype
        )
        condition = pipe._encode_vae_image(pixels + strength * noise, "cuda", 1, True)
        condition = (
            condition.to(embeds.dtype).unsqueeze(1).repeat(1, NUM_FRAMES, 1, 1, 1)
        )
        # The UNet was trained with fps - 1. The MP4 clock is independent.
        ids = [config["conditioning_fps"] - 1, config["motion_bucket_id"], strength]
        time_ids = torch.tensor([ids, ids], dtype=embeds.dtype, device="cuda")
        pipe.scheduler.set_timesteps(config["denoising_steps"], device="cuda")
        latents = pipe.prepare_latents(
            1, NUM_FRAMES, 8, height, width, embeds.dtype, pixels.device, generator
        )
        scale = torch.linspace(
            config["min_guidance_scale"], config["max_guidance_scale"], NUM_FRAMES
        )
        scale = scale.to(latents).view(1, NUM_FRAMES, 1, 1, 1)
        for t in pipe.scheduler.timesteps:
            sample = pipe.scheduler.scale_model_input(torch.cat([latents, latents]), t)
            # The graph owns each cast, including the FP32 timestep binding.
            with torch.autocast("cuda", enabled=False):
                prediction = pipe.unet(
                    sample=torch.cat([sample, condition], dim=2),
                    timestep=t.reshape(1),
                    encoder_hidden_states=embeds,
                    added_time_ids=time_ids,
                )["latent"]
            uncond, cond = prediction.chunk(2)
            latents = pipe.scheduler.step(
                uncond + scale * (cond - uncond), t, latents
            ).prev_sample

    pipe.vae.to(dtype=torch.float16)
    video = pipe.decode_latents(latents, NUM_FRAMES, config["decode_chunk_size"])
    return pipe.image_processor.postprocess(video[0].transpose(0, 1), output_type="pil")


def main():
    requests = read_requests(__doc__, image_only=True)
    config = json.loads(CONFIG.read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = load_pipeline(config)
    for request in requests:
        with Image.open(request["image"]) as source:
            image = resize_condition(source.convert("RGB"), config)["image"]
        frames = generate(pipe, image, request["seed"], config)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        # Leave x264 at its default quality, as in the C500 evaluation.
        with imageio.get_writer(
            str(output),
            format="FFMPEG",
            fps=config["output_fps"],
            codec="libx264",
            quality=None,
            macro_block_size=None,
        ) as writer:
            for frame in frames:
                writer.append_data(np.asarray(frame))


if __name__ == "__main__":
    main()
