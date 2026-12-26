"""Animate a reference image with Pusa Wan2.2 V1."""

import argparse
import json
from pathlib import Path

import torch
from diffsynth import ModelManagerWan22, Wan22VideoPusaMultiFramesPipeline, save_video
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.video_diffusion import parse_video_requests


def load_pipeline(config, *, device="cuda"):
    root = Path(snapshot_download(**config["checkpoint"]))
    high = sorted(
        str(path) for path in (root / "high_noise_model").glob("*.safetensors")
    )
    low = sorted(str(path) for path in (root / "low_noise_model").glob("*.safetensors"))
    manager = ModelManagerWan22(device="cpu")
    manager.load_models(
        [
            high,
            low,
            str(root / "models_t5_umt5-xxl-enc-bf16.pth"),
            str(root / "Wan2.1_VAE.pth"),
        ],
        torch_dtype=torch.bfloat16,
    )
    for adapter in config["lora"]:
        path = hf_hub_download(**config["adapter"], filename=adapter["filename"])
        manager.load_loras_wan22(
            path, lora_alpha=adapter["alpha"], model_type=adapter["model_type"]
        )
    pipe = Wan22VideoPusaMultiFramesPipeline.from_model_manager(
        manager, torch_dtype=torch.bfloat16, device=device
    )
    pipe.enable_vram_management(
        num_persistent_param_in_dit=config["persistent_dit_parameters"]
    )
    return pipe


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    _, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config, device=device)
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        video = pipe(
            prompt=request["prompt"],
            multi_frame_images={
                config["condition_frame"]: (image, config["condition_noise"])
            },
            seed=request["seed"],
            **config["sampling"],
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_video(video, str(output), fps=config["fps"], quality=5)


if __name__ == "__main__":
    main()
