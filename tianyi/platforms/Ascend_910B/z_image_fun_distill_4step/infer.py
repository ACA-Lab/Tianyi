"""Generate a 512 × 512 image with Z-Image Fun Distill in four steps."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_fun_distill_4step.infer import load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/z_image_fun_distill_4step/config.json"
    )
    run_cli(partial(load_pipeline, device="npu:0"), config, __doc__)
