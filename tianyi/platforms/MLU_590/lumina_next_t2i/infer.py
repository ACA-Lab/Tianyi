"""Generate images with Lumina-Next T2I on MLU590."""

import sys
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    sys.modules.update(
        apex=None, deepspeed=None, transformer_engine=None, xformers=None
    )
    from tianyi.models.lumina_next import load_pipeline

    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/lumina_next_t2i/config.json",
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
