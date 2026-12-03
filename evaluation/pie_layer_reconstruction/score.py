"""Measure source reconstruction from ordered RGBA layers on a white background."""

import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image


def white_matte(image):
    base = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(base, image.convert("RGBA")).convert("RGB")


def score_image(source, layers):
    canvas = Image.new("RGBA", layers[0].size)
    for layer in layers:
        canvas = Image.alpha_composite(canvas, layer)
    composite = white_matte(canvas)
    resized = source.resize(composite.size, Image.Resampling.LANCZOS)
    reference = white_matte(resized)
    diff = (
        np.asarray(composite, dtype=np.float64)
        - np.asarray(reference, dtype=np.float64)
    ) / 255
    mse = float(np.mean(diff * diff))
    return composite, {
        "mae": float(np.abs(diff).mean()),
        "rmse": math.sqrt(mse),
        "psnr": -10 * math.log10(max(mse, 1e-10)),
    }


def score(output):
    directory = output / "composites"
    directory.mkdir(exist_ok=True)
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    rows = []
    for request in requests:
        sample = Path(request["output"])
        layers = []
        for index in range(4):
            with Image.open(sample / f"layer_{index:02d}.png") as image:
                layers.append(image.copy())
        with Image.open(request["image"]) as original:
            composite, metrics = score_image(original, layers)
        composite.save(directory / f"{sample.name}.png")
        rows.append({"id": sample.name, **metrics})
    summary = {
        f"layer_reconstruction_{key}_mean": mean(row[key] for row in rows)
        for key in ("mae", "rmse", "psnr")
    }
    (output / "metrics.json").write_text(
        json.dumps({**summary, "samples": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    score(Path("/outputs"))
