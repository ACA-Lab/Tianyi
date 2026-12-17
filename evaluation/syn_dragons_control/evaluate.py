"""Evaluate 100 fixed shape and color conditions for Syn-dragonsMY."""

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np

from tianyi.models.syn_dragons_my.infer import generate, load_model, parse_rgb


def conditions():
    for position in range(100):
        shape = "round" if position < 50 else "oval"
        rgb = colorsys.hsv_to_rgb((position % 50) / 50, 0.72, 0.82)
        color = "#" + "".join(f"{round(channel * 255):02X}" for channel in rgb)
        yield position, shape, color, 42 + position


def score(image, shape, color):
    pixels = np.asarray(image)
    mask = np.any(pixels < 245, axis=2)
    if mask.sum() < 8:
        raise ValueError("The generated foreground contains fewer than eight pixels.")
    y, x = np.where(mask)
    aspect = (np.ptp(y) + 1) / (np.ptp(x) + 1)
    predicted = "oval" if aspect >= 1.15 else "round"
    body = mask & (pixels.min(axis=2) > 45) & (pixels.max(axis=2) < 250)
    rgb = np.median(
        pixels[body if body.sum() >= 8 else mask].astype(np.float32), axis=0
    )
    return {
        "shape_correct": predicted == shape,
        "predicted_shape": predicted,
        "bbox_height_to_width": float(aspect),
        "rgb_mae": float(np.abs(rgb - parse_rgb(color)).mean()),
    }


def main(load_decoder=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/syn_dragons_control")
    )
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    model = load_decoder()
    results = []
    for index, shape, color, seed in conditions():
        image = generate(model, shape, color, seed)
        image.save(output / f"{index:03d}.png")
        results.append(
            {
                "index": index,
                "shape": shape,
                "color": color,
                "seed": seed,
                **score(image, shape, color),
            }
        )
    errors = [row["rgb_mae"] for row in results]
    metrics = {
        "shape_control_accuracy": float(
            np.mean([row["shape_correct"] for row in results])
        ),
        "mean_rgb_mae": float(np.mean(errors)),
        "median_rgb_mae": float(np.median(errors)),
        "samples": results,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
