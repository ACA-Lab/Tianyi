"""Generate a video with URSA-0.6B-FSQ320 on Ascend 910B."""

import json
from pathlib import Path

import torch

from tianyi.models.ursa import load_ursa
from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.ursa_06b_fsq320.sampling import TokenSampler

CONFIG = Path(__file__).resolve().parents[3] / "models/ursa_06b_fsq320/config.json"


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    use_fp32()
    pipe = load_ursa(config).to(torch.device("npu:0"))
    with torch.inference_mode():
        for row in requests:
            frames = pipe(
                prompt=config["prompt_prefix"] + row["prompt"],
                generator=TokenSampler(row["seed"]),
                **config["sampling"],
            ).frames[0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            write_video(frames, str(output), config["fps"])


if __name__ == "__main__":
    main()
