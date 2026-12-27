"""Transfer the style of the second image to the first with FLUX.2 Klein."""

from functools import partial

from tianyi.models.image_to_image import run_cli
from tianyi.models.klein_illustration_style_transfer import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load

load_pipeline = partial(load, loader=infer.load_pipeline)


if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(load_pipeline, infer.edit, infer.CONFIG, __doc__, image_count=2)
