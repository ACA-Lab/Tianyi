"""Edit an RGB source with Texture2Albedo v2 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None
    from tianyi.models.texture2albedo_v2.infer import edit, load_pipeline

    set_precision()
    config = (
        Path(__file__).resolve().parents[3] / "models/texture2albedo_v2/config.json"
    )
    run_cli(partial(load_pipeline, offload_device="mlu:0"), edit, config, __doc__)


if __name__ == "__main__":
    main()
