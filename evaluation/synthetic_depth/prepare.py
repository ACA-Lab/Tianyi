"""Rasterize the 15 authored relative depth maps and foreground masks."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SIZE = 512
SCALE = 2
BACKGROUND = 24
SCENES = Path(__file__).with_name("scenes.json")


def draw_shape(draw, kind, geometry, depth):
    if kind == "polygon":
        points = [
            tuple(round(value * SIZE * SCALE) for value in point) for point in geometry
        ]
        draw.polygon(points, fill=depth)
        return

    box = tuple(round(value * SIZE * SCALE) for value in geometry)
    if kind == "line":
        draw.line(box, fill=depth, width=7 * SCALE)
    elif kind == "rect":
        draw.rectangle(box, fill=depth)
    else:
        draw.ellipse(box, fill=depth)


def prepare(output):
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    requests = []
    for position, scene in enumerate(json.loads(SCENES.read_text())):
        scene_id = scene["id"]
        depth = Image.new("L", (SIZE * SCALE, SIZE * SCALE), BACKGROUND)
        draw = ImageDraw.Draw(depth)
        for shape in scene["shapes"]:
            draw_shape(draw, *shape)
        depth = depth.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        depth = depth.filter(ImageFilter.GaussianBlur(radius=1.0))
        depth.save(conditions / f"{scene_id}_depth.png")
        mask = depth.point(lambda value: 255 if value > BACKGROUND + 12 else 0)
        mask.save(conditions / f"{scene_id}_foreground_mask.png")
        requests.append(
            {
                "image": f"/outputs/conditions/{scene_id}_depth.png",
                "prompt": scene["prompt"],
                "seed": 42 + position,
                "output": f"/outputs/generated/{scene_id}.png",
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(request) + "\n" for request in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
