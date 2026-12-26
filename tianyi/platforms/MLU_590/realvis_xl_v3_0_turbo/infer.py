"""Run RealVisXL V3.0 Turbo on MLU590."""

import json
from pathlib import Path

import torch

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion import generate

MODELS = Path(__file__).resolve().parents[3] / "models"


def load_pipeline(config):
    from tianyi.models.stable_diffusion_xl import BASE_CONFIG
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl_pipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True

    base = json.loads((MODELS / "photomaker_sdxl.json").read_text())
    files = {name: base["files"][name] for name in BASE_CONFIG["allow_patterns"]}
    directory = download_files(base["repo_id"], base["revision"], files)
    return load_sdxl_pipeline(config, device="mlu:0", single_file_config=str(directory))


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        MODELS / "realvis_xl_v3_0_turbo" / "config.json",
        __doc__,
        generate=generate,
    )
