"""Generate an image from a scribble and a caption with Anime Painter."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.xinsir_anime_painter import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(
            partial(infer.load_anime_painter, device="npu:0"),
            infer.generate,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
