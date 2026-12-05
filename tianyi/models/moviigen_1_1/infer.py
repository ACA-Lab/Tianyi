"""Generate clips with the native, two-GPU MoviiGen 1.1 pipeline."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    with TemporaryDirectory() as directory:
        batch = Path(directory) / "requests.json"
        batch.write_text(json.dumps(requests, default=str, ensure_ascii=False))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                "--module",
                "tianyi.models.moviigen_1_1._worker",
                str(batch),
                checkpoint,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
