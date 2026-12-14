"""Decode and resize the CMHT pairs with the shared VBench CPU environment."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from vbench2_beta_i2v.utils import (
    dino_transform_Image_internet,
    dino_transform_internet,
    load_video,
)


def main():
    output = Path("/outputs")
    prepared = output / "prepared"
    prepared.mkdir(exist_ok=True)
    transform_image = dino_transform_Image_internet()
    transform_frames = dino_transform_internet()
    for line in (output / "requests.jsonl").read_text().splitlines():
        row = json.loads(line)
        name = Path(row["output"]).stem
        with Image.open(row["image"]) as image:
            initial = transform_image(image)
        frames = transform_frames(load_video(row["output"]))
        if frames.shape != (29, 3, 224, 224):
            raise ValueError(f"Expected 29 decoded CMHT frames in {row['output']}")
        np.save(prepared / f"{name}_image.npy", initial.numpy())
        np.save(prepared / f"{name}_frames.npy", frames.numpy())


if __name__ == "__main__":
    main()
