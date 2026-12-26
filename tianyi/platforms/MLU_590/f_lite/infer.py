"""Generate images with Freepik and fal's F-Lite on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from diffusers.pipelines.pipeline_loading_utils import (
        ALL_IMPORTABLE_CLASSES,
        LOADABLE_CLASSES,
    )
    from f_lite import FLitePipeline
    from huggingface_hub import snapshot_download

    methods = ["save_pretrained", "from_pretrained"]
    for name in ("f_lite", "f_lite.model"):
        LOADABLE_CLASSES[name] = {"DiT": methods}
    ALL_IMPORTABLE_CLASSES["DiT"] = methods

    weights = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = FLitePipeline.from_pretrained(
        weights, torch_dtype=torch.float16, local_files_only=True, use_safetensors=True
    )
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe.to(torch_device="mlu:0")


def main():
    for backend in (
        "deepspeed",
        "transformer_engine",
        "xformers",
        "apex.normalization",
    ):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False

    set_precision()
    torch.set_num_threads(8)
    config = Path(__file__).resolve().parents[3] / "models/f_lite/config.json"
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
