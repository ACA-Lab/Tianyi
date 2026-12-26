"""Fill the green areas of a reference image with Klein Outpaint on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def main():
    sys.modules["transformer_engine"] = None
    import torch_mlu  # noqa: F401

    from tianyi.models.flux2_klein.lora import edit, load_prefixed_lora

    config = (
        Path(__file__).resolve().parents[3] / "models/klein_outpaint_lora/config.json"
    )
    run_cli(
        partial(load_prefixed_lora, device="mlu:0"),
        partial(edit, thumbnail=True),
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
