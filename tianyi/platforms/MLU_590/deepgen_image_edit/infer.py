"""Edit images with DeepGen 1.0 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import initial_noise
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None
    import deepgen_pipeline

    from tianyi.models.deepgen_image_edit import infer

    set_precision()
    # Only the denoising draw uses the per-image seed. The VAE samples independently.
    deepgen_pipeline.randn_tensor = initial_noise
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
