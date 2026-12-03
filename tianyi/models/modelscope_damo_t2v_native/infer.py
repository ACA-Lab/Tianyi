"""Generate 16-frame clips using the native ModelScope 1.4.2 pipeline."""

import json
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    import torch
    from huggingface_hub import snapshot_download
    from modelscope.pipelines import pipeline

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    root = snapshot_download(**config["checkpoint"])
    pipe = pipeline("text-to-video-synthesis", root)
    for row in requests:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        # ModelScope samples the initial noise on CPU using PyTorch's default RNG.
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(row["seed"])
            pipe({"text": row["prompt"]}, output_video=str(output.resolve()))


if __name__ == "__main__":
    main()
