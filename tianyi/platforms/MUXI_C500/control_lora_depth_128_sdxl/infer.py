"""Generate depth-guided SDXL images with Euler ancestral sampling on C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from evaluation.geneval.prepare_midas_MUXIC500 import condition_path
from tianyi.models import comfy_video
from tianyi.models.control_lora_depth_128_sdxl import infer
from tianyi.models.midas_depth import MidasDepth


def cached_depth(source):
    estimator = None

    def estimate(image):
        nonlocal estimator
        path = condition_path(image)
        if path.is_file():
            with Image.open(path) as depth:
                return depth.convert("RGB")
        if estimator is None:
            estimator = MidasDepth(source)
        return estimator(image)

    return estimate


def comfy_server(work, args, *, server_module=None):
    return comfy_video.comfy_server(
        work,
        [
            *args,
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ancestral.py",
        ],
        server_module=server_module,
    )


if __name__ == "__main__":
    nodes = Path(__file__).resolve().parents[1] / "ltx2_fluid_burst/nodes"
    prepare = partial(infer.prepare_workspace, custom_nodes=[nodes])
    with (
        patch.object(infer, "prepare_workspace", prepare),
        patch.object(infer, "comfy_server", comfy_server),
    ):
        infer.run(
            __doc__, depth_factory=cached_depth, empty_cache=torch.cuda.empty_cache
        )
