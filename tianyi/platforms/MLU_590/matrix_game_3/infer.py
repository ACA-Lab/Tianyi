"""Generate a Matrix-Game 3.0 clip from an image and prompt on one MLU590."""

import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

AUTHOR = Path("/opt/tianyi/matrix-game-3/Matrix-Game-3")
CONFIG = Path(__file__).resolve().parents[3] / "models/matrix_game_3/config.json"


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(CONFIG.read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--rdzv-backend=c10d",
        "--rdzv-endpoint=127.0.0.1:0",
        "--local-addr=127.0.0.1",
        "--max-restarts=0",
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

    for row in requests:
        output = Path(row["output"]).resolve()
        if output.suffix != ".mp4":
            raise ValueError("Matrix-Game writes MP4 clips")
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
                str(output.parent),
                "--save_name",
                output.stem,
            ],
            cwd=AUTHOR,
            check=True,
        )


if __name__ == "__main__":
    main()
