"""Generate 2K images with HunyuanImage 2.1 FP8 on Ascend 910B."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.hunyuanimage21 import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_pipeline(config, root):
    infer.prepare_assets(config, root)
    from hyimage.diffusion.pipelines.hunyuanimage_pipeline import HunyuanImagePipeline

    return HunyuanImagePipeline.from_pretrained(
        model_name="hunyuanimage-v2.1", use_fp8=True
    ).to("npu")


if __name__ == "__main__":
    use_fp32()
    with TemporaryDirectory() as directory, cpu_generator():
        run_cli(
            partial(load_pipeline, root=Path(directory)),
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=infer.generate,
        )
