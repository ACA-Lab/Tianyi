"""Generate one reference-anchored clip per request with SVI 2.0 and Wan2.2."""

import json
from pathlib import Path

import torch
from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video_svi import WanVideoSviPipeline
from diffsynth.utils.data import save_video
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.video_diffusion import read_requests


def load_pipeline(config, *, device="cuda"):
    weights = config["base_assets"]
    base = Path(
        snapshot_download(
            **config["base"], allow_patterns=[*weights, "google/umt5-xxl/*"]
        )
    )
    dtype = torch.bfloat16
    offload = {
        "offload_device": "cpu",
        "offload_dtype": dtype,
        "onload_device": "cpu",
        "onload_dtype": dtype,
        "preparing_device": device,
        "preparing_dtype": dtype,
        "computation_device": device,
        "computation_dtype": dtype,
    }
    pipe = WanVideoSviPipeline.from_pretrained(
        torch_dtype=dtype,
        device=device,
        model_configs=[
            ModelConfig(
                path=sorted(str(path) for path in base.glob(pattern)), **offload
            )
            for pattern in weights
        ],
        tokenizer_config=ModelConfig(path=str(base / "google/umt5-xxl")),
        redirect_common_files=False,
        vram_limit=config["vram_limit_gb"],
    )
    for stage, module in (("high", pipe.dit), ("low", pipe.dit2)):
        path = hf_hub_download(**config["lora"], filename=config["lora_files"][stage])
        pipe.load_lora(module, path, alpha=1)
    return pipe


def main(*, device="cuda"):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config, device=device)
    sampling = config["sampling"]
    for request in requests:
        with Image.open(request["image"]) as reference:
            image = reference.convert("RGB").resize(
                (sampling["width"], sampling["height"])
            )
        frames = pipe(
            prompt=request["prompt"],
            seed=request["seed"],
            input_image=image,
            anchor=image,
            **sampling,
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_video(frames, str(output), fps=config["fps"], quality=5)


if __name__ == "__main__":
    main()
