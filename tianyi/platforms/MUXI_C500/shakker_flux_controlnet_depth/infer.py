"""Generate depth-guided images with Shakker FLUX ControlNet on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.shakker_flux_controlnet_depth import infer


def generate(components, request, sampling):
    infer.generate(components, request, {**sampling, "num_inference_steps": 24})


if __name__ == "__main__":
    run_cli(
        infer.load_components,
        generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
