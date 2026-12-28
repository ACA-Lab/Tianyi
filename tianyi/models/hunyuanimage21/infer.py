"""Generate 2K images with HunyuanImage 2.1 FP8 and its refiner."""

import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def prepare_assets(config, root):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    for component in ("dit", "vae"):
        (root / component).symlink_to(checkpoint / component, target_is_directory=True)

    text_encoders = root / "text_encoder"
    text_encoders.mkdir()
    for folder, path in (
        ("llm", snapshot_download(**config["qwen"])),
        ("byt5-small", snapshot_download(**config["byt5"])),
        ("Glyph-SDXL-v2", download_files(**config["glyph"])),
    ):
        (text_encoders / folder).symlink_to(path, target_is_directory=True)

    os.environ["HUNYUANIMAGE_V2_1_MODEL_ROOT"] = str(root)


def load_pipeline(config, root):
    prepare_assets(config, root)
    from hyimage.diffusion.pipelines.hunyuanimage_pipeline import HunyuanImagePipeline

    return HunyuanImagePipeline.from_pretrained(
        model_name="hunyuanimage-v2.1", use_fp8=True
    ).to("cuda")


def generate(pipe, prompt, *, seed, **sampling):
    with torch.inference_mode():
        return pipe(prompt=prompt, seed=seed, **sampling)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run_cli(
            partial(load_pipeline, root=Path(directory)),
            Path(__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
