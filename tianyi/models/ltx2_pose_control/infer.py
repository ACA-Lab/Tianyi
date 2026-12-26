"""Generate a 33-frame LTX-2 video from a sequence of pose maps."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).resolve().parent


def guide_batch(directory, count, size):
    batch = []
    for i in range(count):
        with Image.open(directory / f"guide_{i:03d}.png") as pose:
            resized = pose.convert("RGB").resize(size, Image.Resampling.BICUBIC)
            batch.append(np.asarray(resized, dtype=np.float32) / 255.0)
    return np.stack(batch)


def main(*, server_args=None, prepare_server=None, server_module=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guide-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    canvas = graph["8"]["inputs"]
    width, height = canvas["width"], canvas["height"]
    guides = guide_batch(args.guide_dir, canvas["length"], (width, height))
    graph["5"]["inputs"]["text"] = args.prompt
    graph["12"]["inputs"]["noise_seed"] = args.seed

    with TemporaryDirectory(prefix="ltx2-pose-") as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        np.save(work / "input" / "guide.npy", guides)
        if prepare_server:
            prepare_server(work, config)
        if server_args is None:
            server_args = config["server_args"]
        with comfy_server(work, server_args, server_module=server_module) as server:
            save_output(server, work, graph, args.output)


if __name__ == "__main__":
    main()
