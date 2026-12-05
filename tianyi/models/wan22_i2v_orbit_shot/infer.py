"""Animate a reference image with the Wan2.2 Orbit Shot high- and low-noise adapters."""

import json
from pathlib import Path

import torch
from diffusers import WanImageToVideoPipeline
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests, write_rounded_video
from tianyi.models.wan_image_to_video import prepare_image


def make_generator(device, seed):
    return torch.Generator(device).manual_seed(seed)


@torch.inference_mode()
def main(
    *, device="cuda:0", generator_for=make_generator, save_video=write_rounded_video
):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = snapshot_download(**config["checkpoint"])
    adapters = snapshot_download(**config["adapters"])
    pipe = WanImageToVideoPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.load_lora_weights(adapters, weight_name=config["high"], adapter_name="high")
    pipe.load_lora_weights(
        adapters,
        weight_name=config["low"],
        adapter_name="low",
        load_into_transformer_2=True,
    )
    pipe.transformer.set_adapters("high", 1.0)
    pipe.transformer_2.set_adapters("low", 1.0)
    pipe.enable_model_cpu_offload(device=device)
    grid = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
    for row in requests:
        image = prepare_image(row["image"], config["max_area"], grid)
        frames = pipe(
            image=image,
            prompt=row["prompt"],
            width=image.width,
            height=image.height,
            generator=generator_for(device, row["seed"]),
            **config["sampling"],
        ).frames[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_video(frames, str(output), config["fps"])


if __name__ == "__main__":
    main()
