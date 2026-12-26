"""Generate with FLUX.1-dev and a surface-normal map on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure


def main():
    configure()
    torch.set_num_threads(4)
    from tianyi.models.flux_surface_normals_controlnet.infer import (
        generate,
        load_normals_pipeline,
    )

    config = (
        Path(__file__).resolve().parents[3]
        / "models/flux_surface_normals_controlnet/config.json"
    )
    run_cli(
        partial(load_normals_pipeline, offload_device="mlu:0"),
        partial(generate, device="mlu:0"),
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
