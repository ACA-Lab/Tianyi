"""Generate a luminance-conditioned image with ViscoseBean ControlNet on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.image_to_image import run_cli
from tianyi.models.viscose_brightness_controlnet import infer

if __name__ == "__main__":
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
