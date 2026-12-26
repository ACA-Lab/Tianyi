"""Transfer a reference person's appearance to a source pose on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/leffa/config.json"


def edit(components, request, sampling):
    from tianyi.models.leffa.infer import edit as edit_pose

    torch.mlu.empty_cache()
    edit_pose(components, request, sampling)


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.leffa.infer import load_pipeline

    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        edit,
        CONFIG,
        __doc__,
        image_count=2,
        prompt_required=False,
    )
