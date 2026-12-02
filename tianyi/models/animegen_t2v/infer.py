"""Generate an anime video with the paired AnimeGen denoisers."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    WanPipeline,
    WanTransformer3DModel,
)
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    base = Path(snapshot_download(**config["base"]))
    model = Path(snapshot_download(**config["checkpoint"]))
    lightning = Path(snapshot_download(**config["lightning"]))
    high = WanTransformer3DModel.from_single_file(
        str(model / "high_noise.safetensors"),
        config=str(base / "transformer"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    low = WanTransformer3DModel.from_single_file(
        str(model / "low_noise.safetensors"),
        config=str(base / "transformer_2"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    vae = AutoencoderKLWan.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanPipeline.from_pretrained(
        base,
        transformer=high,
        transformer_2=low,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=config["shift"]),
        vae=vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    for name, filename in zip(("high", "low"), config["lightning"]["allow_patterns"]):
        weight = lightning / filename
        pipe.load_lora_weights(
            str(weight.parent),
            weight_name=weight.name,
            adapter_name=name,
            load_into_transformer_2=name == "low",
        )
    pipe.set_adapters(["high", "low"], adapter_weights=config["adapter_scales"])
    for transformer in (high, low):
        transformer.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16
        )
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
