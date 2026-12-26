"""Recreate the 8-frame Sculpt4D inputs from the pinned MV4DBench views."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

FIXTURES = Path(__file__).with_name("fixtures.json")
DATASET = "SnoopyFan/MV4DBench"
VIEW = "anim_4views/view_az000.mp4"


def prepare_asset(entry, root):
    asset = entry["asset"]
    files = {}
    for name, digest in entry["files"].items():
        source = Path(
            hf_hub_download(
                DATASET,
                f"{asset}/{name}",
                repo_type="dataset",
                revision=entry["revision"],
            )
        )
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"MV4DBench content changed for {asset}/{name}")
        files[name] = source

    folder = root / "dataset" / asset
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    copyfile(files["gt_surfaces.npy"], folder / "gt_surfaces.npy")
    expected = json.loads(files["meta.json"].read_text())["num_frames"]
    positions = {index: position for position, index in enumerate(entry["frames"])}
    video = cv2.VideoCapture(str(files[VIEW]))
    decoded = 0
    written = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if decoded in positions:
                # The first sequence used the largest channel distance from white.
                channel = frame.min(axis=2) if asset == "avacado" else frame.max(axis=2)
                distance = 255 - channel.astype(np.int16)
                alpha = np.clip((distance - 8) * 255 / 20, 0, 255).astype(np.uint8)
                rgba = np.dstack([frame, alpha])
                name = f"frame_{positions[decoded]:04d}.png"
                if not cv2.imwrite(str(frames_dir / name), rgba):
                    raise OSError(f"Failed to write {name}")
                written += 1
            decoded += 1
    finally:
        video.release()
    if decoded != expected or written != len(positions):
        raise ValueError(
            f"Unexpected frame count for {asset}: {decoded} decoded and {written} selected"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    args = parser.parse_args()
    for entry in json.loads(FIXTURES.read_text()):
        prepare_asset(entry, args.folder)


if __name__ == "__main__":
    main()
