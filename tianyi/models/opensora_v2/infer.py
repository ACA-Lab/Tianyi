"""Generate 256p Open-Sora v2 videos through the author's two-stage pipeline."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/opensora-v2")


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = snapshot_download(**config["checkpoint"])
    (SOURCE / "ckpts").symlink_to(weights, target_is_directory=True)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=1",
        "scripts/diffusion/inference.py",
        config["author_config"],
        "--offload-model",
        "true",
        "--text-encoder-cpu",
        "true",
        "--t5.shardformer",
        "false",
    ]
    for request in requests:
        with TemporaryDirectory(prefix="opensora-v2-") as folder:
            subprocess.run(
                [
                    *command,
                    "--save-dir",
                    folder,
                    "--prompt",
                    request["prompt"],
                    "--sampling_option.seed",
                    str(request["seed"]),
                ],
                cwd=SOURCE,
                check=True,
            )
            (video,) = Path(folder).rglob("*.mp4")
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(video, output)


if __name__ == "__main__":
    main()
