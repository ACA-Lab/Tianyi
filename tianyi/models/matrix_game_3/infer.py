"""Generate a clip from a reference image and prompt with Matrix-Game 3.0."""

import json
import subprocess
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

AUTHOR = Path("/opt/tianyi/matrix-game-3/Matrix-Game-3")
CONFIG = Path(__file__).with_name("config.json")


def main(*, rendezvous=("--standalone",)):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(CONFIG.read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        *rendezvous,
        "--nproc_per_node=1",
        "generate.py",
        "--ckpt_dir",
        checkpoint,
        "--t5_cpu",
        "--use_int8",
        "--compile_vae",
    ]
    for option, value in config["sampling"].items():
        command.extend([f"--{option}", str(value)])

    with TemporaryDirectory() as directory:
        for row in requests:
            subprocess.run(
                [
                    *command,
                    "--prompt",
                    row["prompt"],
                    "--image",
                    str(Path(row["image"]).resolve()),
                    "--seed",
                    str(row["seed"]),
                    "--output_dir",
                    directory,
                ],
                cwd=AUTHOR,
                check=True,
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            move(Path(directory) / "generated_video.mp4", output)


if __name__ == "__main__":
    main()
