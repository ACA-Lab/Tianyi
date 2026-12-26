"""Apply the RefControl LoRA with the benchmark's fixed pose reference."""

from functools import partial
from pathlib import Path

from PIL import Image, ImageDraw

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_pipeline


def draw_pose(config):
    pose = Image.new("RGB", (512, 512), "black")
    draw = ImageDraw.Draw(pose)
    points = config["pose"]["points"]
    for index, (a, b) in enumerate(config["pose"]["edges"]):
        color = ((index * 43) % 255, 255 - (index * 29) % 200, 130)
        draw.line((*points[a], *points[b]), fill=color, width=10)
    for x, y in points.values():
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="white")
    return pose


def prepare_pose(config):
    return load_pipeline(config), draw_pose(config)


def combine(image, size, *, pose):
    combined = Image.new("RGB", (1024, 512), "white")
    combined.paste(image.resize((512, 512)), (0, 0))
    combined.paste(pose, (512, 0))
    return combined


def edit_pose(model, request, sampling, *, generator_device="cuda:0"):
    pipeline, pose = model
    edit(
        pipeline,
        request,
        sampling,
        prepare_image=partial(combine, pose=pose),
        generator_device=generator_device,
    )


if __name__ == "__main__":
    run_cli(prepare_pose, edit_pose, Path(__file__).with_name("config.json"), __doc__)
