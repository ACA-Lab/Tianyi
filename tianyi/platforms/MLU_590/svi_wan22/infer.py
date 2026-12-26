"""Generate one reference-anchored clip per request with SVI 2.0 and Wan2.2."""

import json
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/svi_wan22/config.json"


def load_pipeline(config):
    for optional in ("xformers", "deepspeed", "transformer_engine"):
        sys.modules[optional] = None

    from diffsynth.core import ModelConfig
    from diffsynth.models import wan_video_dit
    from diffsynth.pipelines.wan_video_svi import WanVideoSviPipeline

    if not wan_video_dit.FLASH_ATTN_2_AVAILABLE or wan_video_dit.FLASH_ATTN_3_AVAILABLE:
        raise RuntimeError("SVI on MLU590 requires FlashAttention 2")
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
        "preparing_device": "mlu",
        "preparing_dtype": dtype,
        "computation_device": "mlu",
        "computation_dtype": dtype,
    }
    pipe = WanVideoSviPipeline.from_pretrained(
        torch_dtype=dtype,
        device="mlu",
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


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    torch.mlu.set_device(0)
    set_precision()
    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config)
    from diffsynth.utils.data import save_video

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
