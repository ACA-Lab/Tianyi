"""Animate an image with the HunyuanVideo-I2V 720p sampler."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

ENTRY = "/opt/tianyi/hunyuan-video-i2v/sample_image2video.py"


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    with TemporaryDirectory() as folder:
        work = Path(folder)
        models = work / "ckpts"
        models.mkdir()
        video = models / "hunyuan-video-i2v-720p"
        video.symlink_to(checkpoint / video.name)
        for key, name in (("llava", "text_encoder_i2v"), ("clip", "text_encoder_2")):
            (models / name).symlink_to(snapshot_download(**config[key]))
        for i, row in enumerate(requests):
            dest = Path(row["output"]).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            sample = work / f"sample-{i:03d}"
            subprocess.run(
                [
                    sys.executable,
                    ENTRY,
                    "--model-base",
                    models,
                    "--i2v-dit-weight",
                    video / "transformers/mp_rank_00_model_states.pt",
                    "--i2v-image-path",
                    Path(row["image"]).resolve(),
                    "--prompt",
                    row["prompt"],
                    "--seed",
                    str(row["seed"]),
                    "--save-path",
                    sample,
                    *config["arguments"],
                ],
                cwd=work,
                env={**os.environ, "MODEL_BASE": str(models)},
                check=True,
            )
            (clip,) = sample.glob("*.mp4")
            shutil.move(clip, dest)


if __name__ == "__main__":
    main()
