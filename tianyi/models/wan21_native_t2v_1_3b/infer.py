"""Generate a text-conditioned video with the native Wan2.1 sampler."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from wan import WanT2V
from wan.configs import WAN_CONFIGS
from wan.utils.utils import cache_video

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = WanT2V(
        config=WAN_CONFIGS["t2v-1.3B"],
        checkpoint_dir=snapshot_download(**config["checkpoint"]),
        device_id=0,
    )
    for row in requests:
        video = model.generate(
            input_prompt=row["prompt"], seed=row["seed"], **config["sampling"]
        )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        cache_video(
            video[None],
            save_file=str(output),
            fps=config["fps"],
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )


if __name__ == "__main__":
    main()
