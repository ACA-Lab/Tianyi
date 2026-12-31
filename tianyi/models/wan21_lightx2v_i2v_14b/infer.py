"""Generate a video from a reference image using Wan2.1 14B and LightX2V."""

import json
from pathlib import Path

from lightx2v.utils.utils import save_to_video

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_lightx2v import load_pipeline


def main(*, sampling_overrides=None):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    if sampling_overrides:
        config["sampling"].update(sampling_overrides)
    pipe = load_pipeline(config)
    for row in requests:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        result = pipe.generate(
            prompt=row["prompt"],
            image_path=str(row["image"]),
            seed=row["seed"],
            return_result_tensor=True,
        )
        save_to_video(result["video"], str(output), fps=config["fps"], method="ffmpeg")


if __name__ == "__main__":
    main()
