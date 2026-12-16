"""Generate 128 × 128 portraits with the Obama DDPM on MLU590."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/obama_ddpm/config.json"


def load_pipeline(repo, revision, *, dtype, device):
    from diffusers import DDPMPipeline

    files = json.loads(Path(__file__).with_name("config.json").read_text())["files"]
    folder = Path(
        snapshot_download(repo, revision=revision, allow_patterns=list(files))
    )
    for name, expected in files.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected DDPM file at revision {revision}: {name}")
    return DDPMPipeline.from_pretrained(
        folder, torch_dtype=dtype, local_files_only=True, use_safetensors=True
    ).to(device)


def main():
    prepare_runtime()
    from diffusers.pipelines.ddpm import pipeline_ddpm
    from diffusers.schedulers import scheduling_ddpm

    from tianyi.models.unconditional_ddpm import run_cli

    offset = 0
    randn = pipeline_ddpm.randn_tensor

    def draw(*args, generator, **kwargs):
        nonlocal offset
        native = randn(*args, generator=generator, **kwargs)
        samples, offset = normal_noise(generator.initial_seed(), native.numel(), offset)
        # CUDA applies the zero mean after the normal transform, clearing signed zero.
        samples += 0.0
        return torch.from_numpy(samples).reshape_as(native).to(native.device)

    def initial(*args, **kwargs):
        nonlocal offset
        offset = 0
        return draw(*args, **kwargs)

    with (
        patch.object(pipeline_ddpm, "randn_tensor", initial),
        patch.object(scheduling_ddpm, "randn_tensor", draw),
    ):
        run_cli(CONFIG, device="mlu:0", load_pipeline=load_pipeline)


if __name__ == "__main__":
    main()
