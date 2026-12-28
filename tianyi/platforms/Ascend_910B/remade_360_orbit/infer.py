"""Animate a reference image with Remade 360 Orbit on one Ascend 910B."""

import json
from pathlib import Path

from tianyi.models.png_video import encode_frames
from tianyi.models.remade_wan_i2v import load_workflow
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.remade_wan import generate


def save_frames(frames, graph, folder, target):
    import nodes

    prefix = graph["14"]["inputs"]["filename_prefix"]
    saved = nodes.SaveImage().save_images(frames, prefix)
    paths = [
        folder / item["subfolder"] / item["filename"] for item in saved["ui"]["images"]
    ]
    encode_frames(paths, target)
    for path in paths:
        path.unlink()


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = Path(__file__).resolve().parents[3] / "models/remade_360_orbit/config.json"
    family, graph = load_workflow(json.loads(config.read_text()))
    generate(family, graph, requests, save_frames)


if __name__ == "__main__":
    main()
