"""Run the SVG-T2I author sampler with the stage-four T274M checkpoint."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.text_to_image import run_cli

SOURCE = Path("/opt/tianyi/svg-t2i")
AUTOENCODER_CONFIG = "pre-trained/autoencoder/svg_autoencoder_P_stage3_1024.yaml"


def load_pipeline(config):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    text_encoder = snapshot_download(**config["text_encoder"])
    dinov3 = Path(hf_hub_download(**config["dinov3"]))
    return checkpoint / "pre-trained", text_encoder, dinov3


@contextmanager
def sample_images(pipeline, requests, *, seed, **sampling):
    checkpoint, text_encoder, dinov3 = pipeline
    with TemporaryDirectory(prefix="svg-t2i-") as directory:
        work = Path(directory)
        weights = work / "pre-trained"
        weights.mkdir()
        for path in checkpoint.iterdir():
            (weights / path.name).symlink_to(path, target_is_directory=path.is_dir())
        (weights / dinov3.name).symlink_to(dinov3)
        (work / "dinov3").symlink_to(SOURCE / "dinov3", target_is_directory=True)
        captions = work / "prompt.jsonl"
        captions.write_text("".join(json.dumps(request) + "\n" for request in requests))
        output = work / "output"
        command = [
            sys.executable,
            str(SOURCE / "sample_svg_t2i.py"),
            "--caption_path",
            str(captions),
            "--image_save_path",
            str(output),
            "--ckpt",
            "pre-trained/dit-stage4-T274M",
            "--autoencoder_path",
            AUTOENCODER_CONFIG,
            "--seed",
            str(seed),
            "--ema",
        ]
        for flag, value in sampling.items():
            command.extend((f"--{flag}", str(value)))
        subprocess.run(
            command,
            cwd=work,
            env={**os.environ, "SVG_TEXT_ENCODER": text_encoder},
            check=True,
        )
        yield output / "images"


def generate_image(pipeline, prompt, *, seed, **sampling):
    with sample_images(pipeline, [{"prompt": prompt}], seed=seed, **sampling) as images:
        with Image.open(next(images.glob("*.png"))) as image:
            return image.copy()


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
