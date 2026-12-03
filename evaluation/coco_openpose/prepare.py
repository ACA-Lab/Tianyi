"""Render the frozen COCO val2014 keypoint subset as pose maps."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from evaluation.coco_images import annotation_archive

PROMPT = "full-body photo of one person"
COLORS = [
    "#ff5555",
    "#ffa500",
    "#ffee00",
    "#50ff50",
    "#00eecc",
    "#5599ff",
    "#8855ff",
    "#ff55dd",
]


def select_people(dataset):
    images = {row["id"]: row for row in dataset["images"]}
    eligible = defaultdict(list)
    for person in dataset["annotations"]:
        visibility = person["keypoints"][2::3]
        labeled = sum(value > 0 for value in visibility)
        visible = visibility.count(2)
        image = images[person["image_id"]]
        width, height = person["bbox"][2:]
        if (
            labeled >= 12
            and visible >= 8
            and width >= 70
            and height >= 100
            and width * height / (image["width"] * image["height"]) >= 0.04
        ):
            eligible[image["id"]].append((person, labeled, visible))
    for image_id in random.Random(42).sample(sorted(eligible), 100):
        person, _, _ = max(
            eligible[image_id], key=lambda item: (item[0]["area"], item[1], item[2])
        )
        yield images[image_id], person


def render_pose(image, person, skeleton, size):
    x, y, width, height = person["bbox"]
    cx, cy = x + width / 2, y + height / 2
    x0, y0 = max(0.0, cx - 0.575 * width), max(0.0, cy - 0.575 * height)
    x1 = min(float(image["width"]), cx + 0.575 * width)
    y1 = min(float(image["height"]), cy + 0.575 * height)
    scale = min(512.0 / (x1 - x0), 512.0 / (y1 - y0))
    ox, oy = (512 - (x1 - x0) * scale) / 2, (512 - (y1 - y0) * scale) / 2
    factor = size / 512

    joints = iter(person["keypoints"])
    visibility, points = [], []
    for px, py, value in zip(joints, joints, joints):
        visibility.append(value)
        point = ((ox + (px - x0) * scale) * factor, (oy + (py - y0) * scale) * factor)
        points.append(point if value else None)

    canvas = Image.new("RGB", (size, size), "black")
    draw = ImageDraw.Draw(canvas)
    for index, (start, end) in enumerate(skeleton):
        a, b = points[start - 1], points[end - 1]
        if a is not None and b is not None:
            draw.line([a, b], fill=COLORS[index % len(COLORS)], width=9)
    for point in points:
        if point is not None:
            px, py = point
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill="white")

    return canvas, {
        "image_id": image["id"],
        "annotation_id": person["id"],
        "keypoints": points,
        "visibility": visibility,
        "bbox_area": width * height * scale * scale * factor**2,
        "instance_area": person["area"] * scale * scale * factor**2,
    }


def prepare(output, size):
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    with annotation_archive() as archive:
        dataset = json.loads(archive.read("annotations/person_keypoints_val2014.json"))
    skeleton = dataset["categories"][0]["skeleton"]
    # The frozen renderer also connects each wrist to its hip.
    skeleton[12:12] = [(10, 12), (11, 13)]
    references = []
    with (output / "requests.jsonl").open("w") as requests:
        for index, (image, person) in enumerate(select_people(dataset)):
            name = f"{index:03d}.png"
            canvas, reference = render_pose(image, person, skeleton, size)
            canvas.save(conditions / name)
            references.append(reference)
            request = {
                "image": f"/outputs/conditions/{name}",
                "output": f"/outputs/generated/{name}",
                "prompt": PROMPT,
                "seed": 42 + index,
            }
            requests.write(json.dumps(request) + "\n")
    (output / "references.json").write_text(json.dumps(references, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(512, 1024), required=True)
    prepare(Path("/outputs"), parser.parse_args().size)
