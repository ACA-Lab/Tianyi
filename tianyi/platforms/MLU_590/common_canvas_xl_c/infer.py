"""Generate images with CommonCanvas XL-C on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sd_ancestral import generate


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/common_canvas_xl_c"
    run_cli(
        load_pipeline,
        model / "config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
