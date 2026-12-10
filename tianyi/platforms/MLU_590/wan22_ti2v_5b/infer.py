"""Generate Wan2.2 TI2V 5B clips with Diffusers on MLU590."""

import sys
import warnings
from contextlib import nullcontext
from pathlib import Path

from tianyi.models.video_diffusion import run_cli


def main():
    for optional in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[optional] = None
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )

    import torch

    from tianyi.models.wan_text_to_video import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(8)
    set_precision()
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/wan22_ti2v_5b/config.json",
        placement_override="resident",
        resident_device="mlu:0",
        inference_context=nullcontext,
    )


if __name__ == "__main__":
    main()
