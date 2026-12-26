"""Generate Wan2.1 four-step video with the LightX2V distillation CLI."""

import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main(module="lightx2v.infer"):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    for request in requests:
        target = Path(request["output"])
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                module,
                "--model_cls",
                "wan2.1_distill",
                "--task",
                "t2v",
                "--model_path",
                checkpoint,
                "--config_json",
                str(Path(__file__).with_name("sampling.json")),
                "--prompt",
                request["prompt"],
                "--negative_prompt",
                config["negative_prompt"],
                "--seed",
                str(request["seed"]),
                "--save_result_path",
                str(target),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
