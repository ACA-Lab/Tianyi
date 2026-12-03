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


def render_scene(shapes, mode, background):
    image = Image.new(mode, (SIZE * SCALE, SIZE * SCALE), background)
    draw = ImageDraw.Draw(image)
    for shape in shapes:
        draw_shape(draw, *shape)
    image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return image.filter(ImageFilter.GaussianBlur(radius=1.0))


def prepare(output, *, condition="depth", first_seed=42):
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    requests = []
    for position, scene in enumerate(json.loads(SCENES.read_text())):
        scene_id = scene["id"]
        depth = render_scene(scene["shapes"], "L", BACKGROUND)
        depth.save(conditions / f"{scene_id}_depth.png")
        mask = depth.point(lambda value: 255 if value > BACKGROUND + 12 else 0)
        mask.save(conditions / f"{scene_id}_foreground_mask.png")
        requests.append(
            {
                "image": f"/outputs/conditions/{scene_id}_{condition}.png",
                "prompt": scene["prompt"],
                "seed": first_seed + position,
                "output": f"/outputs/generated/{scene_id}.png",
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(request) + "\n" for request in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
