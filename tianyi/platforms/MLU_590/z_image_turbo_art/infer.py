"""Generate illustrations with Z-Image-Turbo-Art on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.z_image.infer import generate

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.z_image_turbo_art.infer import load_pipeline
    from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

    install_complex_cpu()
    run_cli(
        partial(load_pipeline, device="mlu:0", threads=4),
        Path(__file__).resolve().parents[3] / "models/z_image_turbo_art/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
