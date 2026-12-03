"""Generate a clip with the publisher's SkyReels V2 command."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def generate(config_path):
    config = json.loads(config_path.read_text())
    image_conditioned = config["task"] == "i2v"
    requests = read_requests(__doc__, image_conditioned=image_conditioned)
    checkpoint = snapshot_download(**config["checkpoint"])
    source = Path(os.environ.get("TIANYI_SKYREELS_ROOT", "/opt/tianyi/skyreels"))
    command = [sys.executable]
    if config["ranks"] > 1:
        command.extend(
            [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={config['ranks']}",
            ]
        )
    command.extend(
        [source / config["entrypoint"], "--model_id", checkpoint, *config["arguments"]]
    )
    for row in requests:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as folder:
            inputs = [
                "--prompt",
                row["prompt"],
                "--seed",
                str(row["seed"]),
                "--outdir",
                str(Path(folder).resolve()),
            ]
            if image_conditioned:
                inputs.extend(["--image", str(Path(row["image"]).resolve())])
            subprocess.run([*command, *inputs], check=True)
            (video,) = Path(folder).glob("*.mp4")
            video.replace(output)
