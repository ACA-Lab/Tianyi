"""Generate 81-frame clips with AnyFlow Wan 1.3B on Ascend."""

import json
from pathlib import Path

import torch

from tianyi.models.anyflow_wan_13b import infer as wan
from tianyi.models.video_diffusion import read_requests, write_truncated_video
from tianyi.platforms.Ascend_910B.device import use_fp32


@torch.inference_mode()
def generate(pipe, config, requests):
    for row in requests:
        generator = torch.Generator().manual_seed(row["seed"])
        video = pipe(prompt=row["prompt"], generator=generator, **config["sampling"])
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_truncated_video(video.frames[0], str(output), fps=config["fps"])


def main():
    requests = read_requests(__doc__)
    use_fp32()
    config = json.loads(Path(wan.__file__).with_name("config.json").read_text())
    pipe = wan.load_pipeline(config).to("npu:0")
    generate(pipe, config, requests)


if __name__ == "__main__":
    main()
