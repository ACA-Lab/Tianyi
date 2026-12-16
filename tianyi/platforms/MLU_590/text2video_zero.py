"""Generate four-frame Text2Video-Zero clips on MLU590."""

import json
import math
import sys
import warnings
from pathlib import Path

from tianyi.models.video_diffusion import read_requests, write_rounded_video


def reflection_index(coordinate, size):
    pixel = ((coordinate.float() + 1) * size - 1) / 2
    distance = (pixel + 0.5).abs()
    offset = distance.remainder(size)
    even = (distance / size).floor().long().remainder(2) == 0
    reflected = offset.where(even, size - offset) - 0.5
    return reflected.clamp(0, size - 1).round().long()


def install_motion_warp():
    from diffusers.pipelines.text_to_video_synthesis import (
        pipeline_text_to_video_zero as native,
    )

    original = native.grid_sample

    def grid_sample(
        latent, grid, mode="bilinear", padding_mode="zeros", align_corners=None
    ):
        if (
            latent.device.type != "mlu"
            or mode != "nearest"
            or padding_mode != "reflection"
            or align_corners
        ):
            return original(latent, grid, mode, padding_mode, align_corners)
        height, width = latent.shape[-2:]
        x = reflection_index(grid[..., 0], width)
        y = reflection_index(grid[..., 1], height)
        indices = (y * width + x).flatten(1).unsqueeze(1)
        indices = indices.expand(-1, latent.shape[1], -1)
        return (
            latent.flatten(2)
            .gather(2, indices)
            .reshape(*latent.shape[:2], *grid.shape[1:3])
        )

    native.grid_sample = grid_sample


def draw_latents(shape, *, generator, device, dtype):
    import torch

    from tianyi.platforms.MLU_590.a100_noise import normal_noise

    # The first frame and the three warped frames draw from one generator.
    noise, offset = normal_noise(
        generator.initial_seed(), math.prod(shape), generator.get_offset()
    )
    generator.set_offset(offset)
    return torch.from_numpy(noise.astype("float16")).reshape(shape).to(device)


def generate(model, description, *, a100_noise=False, prepare=None):
    requests = read_requests(description)
    for optional in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[optional] = None
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )

    import torch
    from diffusers import TextToVideoZeroPipeline
    from huggingface_hub import snapshot_download

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(8)
    set_precision()
    config_path = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    config = json.loads(config_path.read_text())
    checkpoint = snapshot_download(
        config["repo_id"],
        revision=config["revision"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "unet/*",
            "vae/*",
        ],
    )
    pipe = TextToVideoZeroPipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=False,
        safety_checker=None,
        feature_extractor=None,
    ).to("mlu:0")
    install_motion_warp()
    if prepare is not None:
        prepare(pipe)
    if a100_noise:
        from diffusers.pipelines.text_to_video_synthesis import (
            pipeline_text_to_video_zero,
        )

        pipeline_text_to_video_zero.randn_tensor = draw_latents
    with torch.inference_mode():
        for row in requests:
            generator = torch.Generator("mlu:0").manual_seed(row["seed"])
            frames = pipe(
                prompt=row["prompt"],
                generator=generator,
                output_type="tensor",
                **config["sampling"],
            ).images
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_rounded_video(frames, output, fps=config["fps"])
