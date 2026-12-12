"""Prepare DWPose guides and control keypoints from the author's walking clip."""

import itertools
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from torch.hub import download_url_to_file

from evaluation.davis_pose.data import estimate, load_detector

FIXTURE = Path(__file__).with_name("fixture.json")


def prepare(source, output, count):
    output.mkdir(parents=True, exist_ok=True)
    detector = load_detector(num_threads=8)
    with av.open(str(source)) as clip:
        frames = list(itertools.islice(clip.decode(video=0), count))
    if len(frames) != count:
        raise ValueError(f"Expected {count} guide frames, decoded {len(frames)}")
    for i, frame in enumerate(frames):
        image = frame.to_image()
        image.thumbnail((512, 512))
        guide, keypoints = estimate(detector, np.asarray(image))
        Image.fromarray(guide).save(output / f"guide_{i:03d}.png")
        (output / f"keypoints_{i:03d}.json").write_text(json.dumps(keypoints))


if __name__ == "__main__":
    fixture = json.loads(FIXTURE.read_text())
    source = Path("/outputs/man_walking.mp4")
    if not source.is_file():
        download_url_to_file(
            fixture["video_url"], str(source), hash_prefix=fixture["video_sha256"]
        )
    prepare(source, Path("/outputs/guide"), fixture["frames"])
