"""Rebuild the frozen synthetic peace-sign controls."""

import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

BASE = [
    (250, 420),
    (220, 335),
    (195, 315),
    (160, 285),
    (145, 250),
    (247, 336),
    (270, 270),
    (285, 205),
    (300, 115),
    (247, 336),
    (240, 280),
    (230, 220),
    (225, 145),
    (270, 340),
    (300, 315),
    (335, 340),
    (360, 365),
    (260, 350),
    (305, 360),
    (345, 387),
    (355, 405),
]
CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
]
PROMPT = (
    "A realistic photograph of a smiling person holding up a right hand peace sign, "
    "outdoor rally, detailed natural fingers"
)
NEGATIVE_PROMPT = "extra fingers, deformed hand, blurry, watermark"


def render_condition(position):
    rng = random.Random(17220000 + position)
    angle = math.radians(rng.uniform(-8.0, 8.0))
    scale = rng.uniform(0.92, 1.08)
    tx, ty = rng.uniform(-14, 14), rng.uniform(-14, 14)
    cosine, sine = math.cos(angle), math.sin(angle)

    points = []
    for x, y in BASE:
        dx, dy = (x - 250) * scale, (y - 300) * scale
        points.append(
            (
                round(250 + cosine * dx - sine * dy + tx, 4),
                round(300 + sine * dx + cosine * dy + ty, 4),
            )
        )
    image = Image.new("RGB", (512, 512), "black")
    draw = ImageDraw.Draw(image)
    for start, end in CONNECTIONS:
        draw.line((points[start], points[end]), fill=(255, 145, 75), width=7)
    for x, y in points:
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(110, 245, 235))
    return image, points


def main():
    root = Path("/outputs")
    conditions = root / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    with (root / "requests.jsonl").open("w") as file:
        for position in range(100):
            image, points = render_condition(position)
            path = conditions / f"condition-{position:04d}.png"
            image.save(path)
            row = {
                "position": position,
                "prompt": PROMPT,
                "negative_prompt": NEGATIVE_PROMPT,
                "seed": 42 + position,
                "image": str(path),
                "output": str(root / "images" / f"generated-{position:04d}.png"),
                "landmarks": points,
            }
            file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
