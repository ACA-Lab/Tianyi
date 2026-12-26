"""Animate a reference image with StepVideo TI2V on four MLU590 cards."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

CONFIG = Path(__file__).with_name("config.json")


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(CONFIG.read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    with TemporaryDirectory() as directory:
        batch = Path(directory) / "requests.json"
        batch.write_text(json.dumps(requests, ensure_ascii=False, default=str))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=4",
                "--module",
                "tianyi.platforms.MLU_590.stepvideo_ti2v.worker",
                str(batch),
                checkpoint,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
