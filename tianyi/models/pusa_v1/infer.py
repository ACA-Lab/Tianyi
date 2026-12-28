"""Animate a reference image with Pusa V1 on Wan2.1 T2V 14B."""

import argparse
import json
from pathlib import Path

import torch
from diffsynth import ModelManager, PusaMultiFramesPipeline, save_video
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.video_diffusion import parse_video_requests


def load_pipeline(config, device="cuda"):
    base = Path(snapshot_download(**config["checkpoint"]))
    shards = sorted(
        str(path) for path in base.glob("diffusion_pytorch_model-*.safetensors")
    )
    manager = ModelManager(device="cpu")
    manager.load_models(
        [
            shards,
            str(base / "models_t5_umt5-xxl-enc-bf16.pth"),
            str(base / "Wan2.1_VAE.pth"),
        ],
        torch_dtype=torch.bfloat16,
    )
    manager.load_lora(
        hf_hub_download(**config["adapter"]), lora_alpha=config["lora_alpha"]
    )
    pipe = PusaMultiFramesPipeline.from_model_manager(
        manager, torch_dtype=torch.bfloat16, device=device
    )
    pipe.enable_vram_management(
        num_persistent_param_in_dit=config["persistent_dit_parameters"]
    )
    return pipe


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    _, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config, device)
    sampling = config["sampling"]
    size = (sampling["width"], sampling["height"])
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        video = pipe(
            prompt=request["prompt"],
            multi_frame_images={
                config["condition_frame"]: (image, config["condition_noise"])
            },
            seed=request["seed"],
            **sampling,
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_video(video, str(output), fps=config["fps"], quality=5)


if __name__ == "__main__":
    main()
