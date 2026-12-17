"""Prepare One-to-All controls for the archived DAVIS validation windows."""

import json
from functools import partial
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from evaluation.davis_video_vae.data import validation_archive
from evaluation.one_to_all_davis.evaluate_MLU590 import SAMPLES
from tianyi.models.one_to_all import pose_workdir

OUTPUT = Path("/outputs")
WIDTH, HEIGHT = 672, 384
FRAMES = 41
FPS = 24
PROMPT = "A person moving naturally in the scene."


def extract_inputs():
    reference = OUTPUT / "reference.jpg"
    with ZipFile(validation_archive()) as archive:
        reference.write_bytes(archive.read(SAMPLES["reference"]))
        for row in SAMPLES["samples"]:
            sample = OUTPUT / "source_frames" / row["name"]
            images = OUTPUT / "pose_frames" / row["name"]
            sample.mkdir(parents=True, exist_ok=True)
            images.mkdir(parents=True, exist_ok=True)
            for position in range(FRAMES):
                index = row["start"] + position
                member = f"DAVIS/JPEGImages/480p/{row['sequence']}/{index:05d}.jpg"
                photo = sample / f"{position:05d}.jpg"
                photo.write_bytes(archive.read(member))
                with Image.open(photo) as image:
                    image.convert("RGB").save(
                        images / f"{position:05d}.png", compress_level=1
                    )
    return reference


def write_controls(reference):
    from infer_utils import load_poses_whole_video, resizecrop
    from unit_test.io_utils import save_video

    transform = partial(resizecrop, th=HEIGHT, tw=WIDTH)
    with (OUTPUT / "requests.jsonl").open("w") as requests:
        for row in SAMPLES["samples"]:
            name = row["name"]
            controls = OUTPUT / "controls" / name
            controls.mkdir(parents=True, exist_ok=True)
            pose, image, reference_pose, mask = load_poses_whole_video(
                video_path=str(OUTPUT / "pose_frames" / name),
                reference=str(reference),
                frame_interval=1,
                transform=transform,
                do_align=True,
                alignmode="ref",
                face_change=True,
                head_change=False,
                without_face=False,
            )
            save_video(str(controls / "pose.mp4"), pose.float() / 255 * 2 - 1, fps=FPS)
            image.save(controls / "image_input.png")
            reference_pose.save(controls / "pose_input.png")
            mask.save(controls / "mask_input.png")
            requests.write(
                json.dumps(
                    {"name": name, "control_dir": str(controls), "prompt": PROMPT}
                )
                + "\n"
            )


if __name__ == "__main__":
    reference = extract_inputs()
    with pose_workdir():
        write_controls(reference)
