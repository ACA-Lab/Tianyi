"""Run the dual-guided Versatile Diffusion pipeline on MLU590."""

import sys
from functools import partial
from importlib.resources import files

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("xformers", "transformer_engine", "deepspeed"):
        sys.modules[backend] = None

    from tianyi.models.versatile_diffusion_dual_guided.infer import edit, load_pipeline

    set_precision()
    config = files("tianyi.models.versatile_diffusion_dual_guided") / "config.json"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit, generator_device="mlu:0"),
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
