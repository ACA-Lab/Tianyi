"""Edit a photo using its Canny edges and RGB pixels as references."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.models.klein_refcontrol_canny.infer import edit
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/klein_refcontrol_canny/config.json"
    )
    with cpu_generator():
        run_cli(partial(load, loader=load_pipeline), edit, config, __doc__)
