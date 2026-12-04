"""Generate 480p text-to-video clips with Tencent's HunyuanVideo 1.5."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.hunyuan_video15 import AUTHOR, prepare_assets
from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with TemporaryDirectory(prefix="hunyuan-video15-") as directory:
        model_path = Path(directory)
        prepare_assets(config["checkpoints"], model_path)
        for row in requests:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=1",
                    AUTHOR / "generate.py",
                    "--model_path",
                    model_path,
                    "--prompt",
                    row["prompt"],
                    "--seed",
                    str(row["seed"]),
                    "--output_path",
                    Path(row["output"]).resolve(),
                    *config["author_args"],
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
