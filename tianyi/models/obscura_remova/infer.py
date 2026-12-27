"""Remove foreground occlusions from a 97-frame video with Obscura Remova."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output
from tianyi.models.video_frames import decode_frames, video_stream

MODEL = Path(__file__).resolve().parent


def png_frames(directory):
    for path in sorted(directory.glob("guide_*.png")):
        with Image.open(path) as image:
            yield np.asarray(image.convert("RGB"))


def make_guide(frames, count, width, height):
    guide = np.empty((count, height, width, 3), dtype=np.float32)
    seen = 0
    for index, frame in enumerate(frames):
        if index >= count or frame.shape != guide.shape[1:]:
            raise ValueError(f"Expected {count} guide frames at {width}×{height}.")
        guide[index] = frame
        seen += 1
    if seen != count:
        raise ValueError(f"Expected {count} guide frames, found {seen}.")
    guide /= 255.0
    return guide


def parse_request():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--guide-dir", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    return vars(parser.parse_args())


def save_guide(directory, graph, request):
    canvas = graph["8"]["inputs"]
    width, height, count = canvas["width"], canvas["height"], canvas["length"]
    video = request["video"]
    if video:
        stream = video_stream(video)
        if (stream["width"], stream["height"]) != (width, height):
            raise ValueError(f"--video must be {width}×{height}")
        frames = decode_frames(video, width, height, "null")
    else:
        frames = png_frames(request["guide_dir"])
    np.save(directory / "guide.npy", make_guide(frames, count, width, height))


def main():
    request = parse_request()
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["5"]["inputs"]["text"] = request["prompt"]
    graph["12"]["inputs"]["noise_seed"] = request["seed"]
    with TemporaryDirectory(prefix="obscura-remova-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        save_guide(work / "input", graph, request)
        with comfy_server(work, config["server_args"]) as server:
            save_output(server, work, graph, request["output"])


if __name__ == "__main__":
    main()
