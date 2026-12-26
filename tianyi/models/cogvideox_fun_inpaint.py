"""Generate videos with Alibaba's native CogVideoX-Fun pipeline."""

import json
from pathlib import Path

import torch
from diffusers import CogVideoXDDIMScheduler, DDIMScheduler, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import T5EncoderModel, T5Tokenizer
from videox_fun.models import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
from videox_fun.pipeline.pipeline_cogvideox_fun_inpaint import (
    CogVideoXFunInpaintPipeline,
)
from videox_fun.utils.utils import get_image_to_video_latent, save_videos_grid

from tianyi.models.video_diffusion import read_requests, write_rounded_video


class Float32DecodePipeline(CogVideoXFunInpaintPipeline):
    """Keep the 5B VAE and its decode input in full precision."""

    def decode_latents(self, latents):
        return super().decode_latents(latents.to(self.vae.dtype))


def load_pipeline(config, *, device=None, resident=False):
    checkpoint = snapshot_download(**config["checkpoint"])
    dtype = torch.bfloat16
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        checkpoint,
        subfolder="transformer",
        torch_dtype=dtype,
        low_cpu_mem_usage=config["low_cpu_mem_usage"],
    ).to(dtype)
    vae = AutoencoderKLCogVideoX.from_pretrained(checkpoint, subfolder="vae")
    vae.to(getattr(torch, config["vae_dtype"]))
    schedulers = {
        "CogVideoXDDIMScheduler": CogVideoXDDIMScheduler,
        "DDIMScheduler": DDIMScheduler,
        "EulerDiscreteScheduler": EulerDiscreteScheduler,
    }
    scheduler = schedulers[config["scheduler"]].from_pretrained(
        checkpoint, subfolder="scheduler"
    )
    pipeline = (
        Float32DecodePipeline
        if config["vae_dtype"] == "float32"
        else CogVideoXFunInpaintPipeline
    )
    pipe = pipeline(
        vae=vae,
        tokenizer=T5Tokenizer.from_pretrained(checkpoint, subfolder="tokenizer"),
        text_encoder=T5EncoderModel.from_pretrained(
            checkpoint, subfolder="text_encoder", torch_dtype=dtype
        ),
        transformer=transformer,
        scheduler=scheduler,
    )
    offload_options = {"device": device} if device is not None else {}
    offload_after_merge = config.get("offload_after_merge", False)
    if not resident and not offload_after_merge:
        pipe.enable_model_cpu_offload(**offload_options)
    if "adapter" in config:
        from videox_fun.utils.lora_utils import merge_lora

        weight = hf_hub_download(**config["adapter"])
        merge_lora(
            pipe, weight, config["adapter_strength"], device="cpu", dtype=torch.float32
        )
    if resident:
        pipe.to(device)
    elif offload_after_merge:
        pipe.enable_model_cpu_offload(**offload_options)
    return pipe


def generate(config_path, *, image_conditioned=True, device=None):
    requests = read_requests(__doc__, image_conditioned=image_conditioned)
    config = json.loads(config_path.read_text())
    generate_requests(
        config, requests, image_conditioned=image_conditioned, device=device
    )


def generate_requests(config, requests, *, image_conditioned, device=None):
    pipe = load_pipeline(config, device=device)
    render(pipe, config, requests, image_conditioned=image_conditioned, device=device)


def render(pipe, config, requests, *, image_conditioned, device):
    sampling = config["sampling"]
    with torch.inference_mode():
        for row in requests:
            video, mask, _ = get_image_to_video_latent(
                str(row["image"]) if image_conditioned else None,
                None,
                video_length=sampling["num_frames"],
                sample_size=[sampling["height"], sampling["width"]],
            )
            frames = pipe(
                prompt=row["prompt"],
                video=video,
                mask_video=mask,
                generator=torch.Generator(device=device or "cuda:0").manual_seed(
                    row["seed"]
                ),
                **sampling,
            ).videos
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            if image_conditioned:
                write_rounded_video(
                    frames[0].permute(1, 2, 3, 0).float().cpu().numpy(),
                    output,
                    fps=config["fps"],
                )
            else:
                save_videos_grid(frames, str(output), fps=config["fps"])
