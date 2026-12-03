"""Render luminance ramps and measure low-frequency brightness adherence."""

import argparse
import json
import math
import random
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image

SIZE = 512
PROMPT = (
    "A single bright yellow ceramic mug with delicate blue flowers, "
    "centered on a wooden table, crisp studio product photography."
)


def prepare(output):
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    axis = np.linspace(-1, 1, SIZE)
    x, y = np.meshgrid(axis, axis)
    rng = random.Random(20261108)
    requests = []
    for position in range(100):
        angle = rng.uniform(0, math.tau)
        low, high = rng.uniform(16, 48), rng.uniform(208, 240)
        cosine, sine = math.cos(angle), math.sin(angle)
        limit = abs(cosine) + abs(sine)
        ramp = ((x * cosine + y * sine + limit) / (2 * limit)).clip(0, 1)
        pixels = np.rint(low + (high - low) * ramp).astype(np.uint8)
        name = f"{position:03d}.png"
        Image.fromarray(pixels).save(conditions / name)
        requests.append(
            {
                "image": f"/outputs/conditions/{name}",
                "prompt": PROMPT,
                "seed": 42 + position,
                "output": f"/outputs/generated/{name}",
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def pool16(image):
    return image.reshape(16, 32, 16, 32).mean(axis=(1, 3)).ravel()


def quadrants(image):
    return image.reshape(2, SIZE // 2, 2, SIZE // 2).mean(axis=(1, 3)).ravel()


def sample_metrics(condition, rgb):
    red, green, blue = np.moveaxis(rgb, -1, 0)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    reference, estimate = pool16(condition), pool16(luminance)
    constant = luminance.std() < 1
    scoreable = not constant and reference.std() >= 1e-9 and estimate.std() >= 1
    correlation = float(np.corrcoef(reference, estimate)[0, 1]) if scoreable else 0.0
    target, actual = quadrants(condition), quadrants(luminance)
    hits = pairs = 0
    for i, j in combinations(range(4), 2):
        expected = target[i] - target[j]
        if abs(expected) >= 5:
            observed = actual[i] - actual[j]
            hits += 0.5 if abs(observed) <= 1 else int(observed * expected > 0)
            pairs += 1
    return {
        "low_frequency_pearson_r": correlation,
        "constant_output": bool(constant),
        "constant_low_frequency_or_nonfinite": not scoreable,
        "quadrant_order_hits": hits,
        "quadrant_order_pairs": pairs,
    }


def score(output):
    rows = []
    for position, line in enumerate(
        (output / "requests.jsonl").read_text().splitlines()
    ):
        request = json.loads(line)
        condition_path = output / "conditions" / Path(request["image"]).name
        generated_path = output / "generated" / Path(request["output"]).name
        with Image.open(condition_path) as image:
            condition = np.asarray(image.convert("L"), dtype=np.float64)
        with Image.open(generated_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
        rows.append({"position": position, **sample_metrics(condition, rgb)})
    values = [row["low_frequency_pearson_r"] for row in rows]
    pairs = sum(row["quadrant_order_pairs"] for row in rows)
    hits = sum(row["quadrant_order_hits"] for row in rows)
    metrics = {
        "mean_pearson_r": mean(values),
        "median_pearson_r": median(values),
        "positive_fraction": mean(value > 0 for value in values),
        "quadrant_order_accuracy": hits / pairs if pairs else None,
        "quadrant_order_pairs": pairs,
        "constant_outputs": sum(row["constant_output"] for row in rows),
        "constant_low_frequency_maps": sum(
            row["constant_low_frequency_or_nonfinite"] for row in rows
        ),
        "samples": rows,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score"))
    action = prepare if parser.parse_args().phase == "prepare" else score
    action(Path("/outputs"))


if __name__ == "__main__":
    main()
