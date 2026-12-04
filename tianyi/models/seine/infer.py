"""Animate an image with SEINE's native masked video sampler."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from sample_scripts.with_mask_sample import main as sample_video

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = snapshot_download(**config["base"])
    for request in requests:
        output = Path(request["output"])
        args = OmegaConf.create(
            {
                **config["sampling"],
                "ckpt": checkpoint,
                "pretrained_model_path": base,
                "input_path": str(request["image"]),
                "save_path": str(output.parent),
                "text_prompt": [request["prompt"]],
                "seed": request["seed"],
            }
        )
        sample_video(args, output_path=str(output))


if __name__ == "__main__":
    main()
