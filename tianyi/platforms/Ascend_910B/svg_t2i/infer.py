"""Run SVG-T2I with one prompt per denoising pass on Ascend 910B."""

import json
from pathlib import Path

from PIL import Image

from tianyi.models.svg_t2i import infer
from tianyi.models.text_to_image import read_requests


def main():
    requests, _ = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipeline = infer.load_pipeline(config)
    prompts = [{"prompt": row["prompt"], "seed": row["seed"]} for row in requests]
    with infer.sample_images(
        pipeline, prompts, seed=prompts[0]["seed"], **config["sampling"]
    ) as images:
        for index, row in enumerate(requests):
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(images / f"{index}.png") as image:
                image.save(output)


if __name__ == "__main__":
    main()
