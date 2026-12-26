"""Run LittleNyima's reverse sampler with one Philox stream per face."""

import json
from pathlib import Path

import torch
from diffusers import UNet2DModel
from diffusers.models.attention_processor import AttnProcessor
from diffusers.utils import numpy_to_pil

from tianyi.models.ddpm_anime_faces_64.infer import DDPMSampler
from tianyi.models.unconditional_ddpm import parse_args
from tianyi.platforms.Ascend_910B.ddpm import capture
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


@torch.inference_mode()
def main():
    args = parse_args()
    use_fp32()
    path = (
        Path(__file__).resolve().parents[3] / "models/ddpm_anime_faces_64/config.json"
    )
    config = json.loads(path.read_text())
    source = config["model"]
    model = (
        UNet2DModel.from_pretrained(
            source["repo_id"],
            revision=source["revision"],
            torch_dtype=torch.float32,
            use_safetensors=True,
        )
        .to("npu:0")
        .eval()
    )
    model.set_attn_processor(AttnProcessor())
    sampler = DDPMSampler(**config["sampling"], device=model.device)
    size = model.config.sample_size
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graphs = {}
    for start in range(0, args.count, 20):
        count = min(20, args.count - start)
        shape = (count, model.config.in_channels, size, size)
        # The author draws noise even for the final step with zero variance.
        rng = Philox(args.seed + start, sampler.steps + 1)
        image = rng.draw(shape, device=model.device, dtype=model.dtype)
        if count not in graphs:
            graphs[count] = capture(model, image, sampler.timesteps[:1])
        buffer, step, graph, prediction = graphs[count]
        for index, timestep in enumerate(sampler.timesteps):
            buffer.copy_(image)
            step.copy_(sampler.timesteps[index : index + 1])
            graph.replay()
            noise = rng.draw(shape, device=model.device, dtype=model.dtype)
            image = sampler.reverse(
                sampler.steps - 1 - index, timestep, prediction, image, noise
            )
        if not torch.isfinite(image).all().item():
            raise ValueError(f"Non-finite DDPM output at batch offset {start}")
        pixels = (image / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1)
        for position, result in enumerate(numpy_to_pil(pixels.numpy()), start):
            result.save(args.output_dir / f"{position:04d}.png")


if __name__ == "__main__":
    main()
