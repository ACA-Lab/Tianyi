"""Generate images with the Canopus FaceRealism LoRA and its activation phrase."""

import json
from pathlib import Path

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import generate_image
from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config)
    for request in requests:
        image = generate_image(
            pipe,
            "Realism, " + request["prompt"],
            seed=request["seed"],
            **config["sampling"],
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
