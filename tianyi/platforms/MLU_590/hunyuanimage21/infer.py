"""Generate 2K images with the HunyuanImage 2.1 FP8 base and refiner on MLU590."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.hunyuanimage21.infer import prepare_assets
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config, root):
    prepare_assets(config, root)
    set_precision()
    from hyimage.diffusion.pipelines.hunyuanimage_pipeline import HunyuanImagePipeline

    return HunyuanImagePipeline.from_pretrained(
        model_name="hunyuanimage-v2.1",
        use_fp8=True,
        enable_stage1_offloading=False,
        enable_refiner_offloading=False,
        enable_text_encoder_offloading=False,
        enable_full_dit_offloading=False,
        enable_vae_offloading=False,
        enable_byt5_offloading=False,
    ).to("mlu:0")


def generate(pipe, prompt, *, seed, **sampling):
    return pipe(prompt=prompt, seed=seed, **sampling)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run_cli(
            partial(load_pipeline, root=Path(directory)),
            Path(__file__).resolve().parents[3] / "models/hunyuanimage21/config.json",
            __doc__,
            generate=generate,
            sampling_overrides={"num_images_per_prompt": 1},
        )
