"""Add an object and blend it with the source photograph on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.diffree import infer
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def edit(pipe, request, sampling):
    # The image and mask use the first two draws. The last Euler step adds no noise.
    stream = Philox(request["seed"], sampling["steps"] + 1)

    def draw(latent):
        return stream.draw(latent.shape, device=latent.device, dtype=latent.dtype)

    infer.edit(pipe, request, sampling, randn_like=draw)


if __name__ == "__main__":
    use_fp32()
    run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
