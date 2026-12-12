"""Animate an image with SEINE's native masked video sampler."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from sample_scripts.with_mask_sample import main as sample_video

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    snapshot = Path(snapshot_download(**config["base"]))
    # Keep the SD 1.4 BIN files selected even if the cache also has safetensors.
    with TemporaryDirectory() as directory:
        base = Path(directory)
        for pattern in config["base"]["allow_patterns"]:
            for source in snapshot.glob(pattern):
                target = base / source.relative_to(snapshot)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source)
        for request in requests:
            output = Path(request["output"])
            args = OmegaConf.create(
                {
                    **config["sampling"],
                    "ckpt": checkpoint,
                    "pretrained_model_path": directory,
                    "input_path": str(request["image"]),
                    "save_path": str(output.parent),
                    "text_prompt": [request["prompt"]],
                    "seed": request["seed"],
                }
            )
            sample_video(args, output_path=str(output))


if __name__ == "__main__":
    main()
