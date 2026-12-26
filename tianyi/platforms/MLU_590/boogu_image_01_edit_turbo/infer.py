"""Edit an image in four DMD steps with Boogu Image 0.1 Edit Turbo on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.boogu_image import install_rotary, prepare_runtime


def main():
    prepare_runtime(native_rms_norm=True)
    install_rotary(freqs_dtype=torch.float32)

    from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

    from tianyi.models.boogu_image import edit_image, load_pipeline

    load = partial(
        load_pipeline,
        pipeline_class=BooguImageTurboPipeline,
        prompt_list=True,
        device="mlu:0",
    )
    edit = partial(edit_image, generator_device="mlu:0")
    config = (
        Path(__file__).resolve().parents[3]
        / "models/boogu_image_01_edit_turbo/config.json"
    )
    run_cli(load, edit, config, __doc__)


if __name__ == "__main__":
    main()
