"""Generate a video from text using Wan2.1 14B and LightX2V."""

import json
from pathlib import Path

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_lightx2v import load_pipeline


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config)
    for row in requests:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        # WanScheduler creates a seeded CUDA generator when its existing generator is cleared.
        pipe.runner.scheduler.generator = None
        pipe.generate(
            prompt=row["prompt"], seed=row["seed"], save_result_path=str(output)
        )


if __name__ == "__main__":
    main()
