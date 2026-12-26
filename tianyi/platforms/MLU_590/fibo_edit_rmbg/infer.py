"""Extract a foreground RGBA image and its raw alpha matte on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def main():
    sys.modules["transformer_engine"] = None
    import torch_mlu  # noqa: F401

    from tianyi.models.fibo_edit_rmbg.infer import edit, load_pipeline

    config = Path(__file__).resolve().parents[3] / "models/fibo_edit_rmbg/config.json"
    run_cli(
        partial(load_pipeline, offload_device="mlu:0"),
        partial(edit, generator_device="mlu:0"),
        config,
        __doc__,
        prompt_required=False,
    )


if __name__ == "__main__":
    main()
