"""Generate video with the Mochi Dissolve LoRA on MLU590."""

import json
import sys
import warnings
from contextlib import contextmanager
from functools import partial
from pathlib import Path


def resolve_checkpoint(config):
    from tianyi.models.modelscope_files import download_files

    platform = json.loads(Path(__file__).with_name("config.json").read_text())
    return download_files(config["checkpoint"]["repo_id"], **platform["modelscope"])


@contextmanager
def inference_context():
    import torch

    with torch.inference_mode(), torch.autocast("mlu", torch.bfloat16):
        yield


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None

    from tianyi.models.mochi_lora_dissolve.infer import load_pipeline
    from tianyi.models.video_diffusion import run_cli
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    config = (
        Path(__file__).resolve().parents[3] / "models/mochi_lora_dissolve/config.json"
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message=r"The operator .* is not currently supported on the MLU backend.*",
        )
        run_cli(
            partial(load_pipeline, resolve_checkpoint=resolve_checkpoint),
            config,
            placement_override="resident",
            resident_device="mlu:0",
            inference_context=inference_context,
        )


if __name__ == "__main__":
    main()
