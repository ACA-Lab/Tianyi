"""Apply a fixed pose with RefControl Kontext LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/refcontrol_pose_kontext_lora/config.json"
)


def load_pose_pipeline(config):
    from tianyi.models.refcontrol_pose_kontext_lora.infer import draw_pose

    return load_pipeline(config), draw_pose(config)


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.refcontrol_pose_kontext_lora.infer import edit_pose

    run_cli(
        load_pose_pipeline,
        partial(edit_pose, generator_device="mlu:0"),
        CONFIG,
        __doc__,
    )
