"""Edit an image with the native JoyAI checkpoint on one MetaX C500."""

import os
import subprocess
import sys
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.joyai_image_edit_native import infer


def edit(weights, request, sampling):
    subprocess.run(
        [
            sys.executable,
            str(infer.SOURCE / "inference.py"),
            "--ckpt-root",
            weights,
            "--config",
            str(infer.SOURCE / "infer_config.py"),
            "--prompt",
            request["prompt"],
            "--image",
            str(request["image"]),
            "--output",
            str(request["output"]),
            "--seed",
            str(request["seed"]),
            "--steps",
            str(sampling["steps"]),
            "--guidance-scale",
            str(sampling["guidance_scale"]),
            "--basesize",
            str(sampling["basesize"]),
        ],
        env={**os.environ, "JOYAI_CHECKPOINT": weights, "HF_HUB_OFFLINE": "1"},
        check=True,
    )


if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
