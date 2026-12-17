"""Generate a video with the HY-OmniWeaving HLWQ Q5 checkpoint."""

import json
import subprocess
import sys
from pathlib import Path

from tianyi.models.hy_omniweaving_hlwq_q5.weights import prepare_weights
from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/omniweaving/generate.py")


def generate(command, load_weights):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = load_weights(config)
    options = [
        argument
        for name, value in config["sampling"].items()
        for argument in (f"--{name}", str(value))
    ]
    for row in requests:
        output = Path(row["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                *command,
                "--model_path",
                str(weights),
                "--prompt",
                row["prompt"],
                "--seed",
                str(row["seed"]),
                "--output_path",
                str(output),
                *options,
            ],
            check=True,
        )


if __name__ == "__main__":
    generate(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            str(SOURCE),
        ],
        prepare_weights,
    )
