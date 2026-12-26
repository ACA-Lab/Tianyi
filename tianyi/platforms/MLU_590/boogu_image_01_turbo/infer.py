"""Generate images with Boogu Image 0.1 Turbo on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.boogu_image import install_rotary, prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/boogu_image_01_turbo/config.json"


def load_pipeline(config):
    prepare_runtime()
    install_rotary()

    from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

    from tianyi.models.boogu_image import load_pipeline as load_checkpoint

    return load_checkpoint(
        config, pipeline_class=BooguImageTurboPipeline, prompt_list=True, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
