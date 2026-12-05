"""Generate a pose-driven video with SCAIL-Preview Q4_K_M."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from tianyi.models.comfy_video import (
    comfy_server,
    image_requests,
    prepare_workspace,
    save_output,
)

MODEL = Path(__file__).resolve().parent


def prepare_poses(video, dest, work, *, width, height, frames, fps):
    filter_chain = (
        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black"
    )
    with TemporaryDirectory(dir=work) as temp:
        folder = Path(temp)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video),
                "-vf",
                filter_chain,
                "-frames:v",
                str(frames),
                "-start_number",
                "0",
                folder / "frame_%03d.png",
            ],
            check=True,
        )
        paths = sorted(folder.glob("frame_*.png"))
        if len(paths) != frames:
            raise ValueError(
                f"Expected {frames} pose frames in {video}, found {len(paths)}"
            )
        poses = []
        for path in paths:
            with Image.open(path) as image:
                poses.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)
        np.save(dest, np.stack(poses))


def generate(requests):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    conditioning = graph["9"]["inputs"]
    with TemporaryDirectory(prefix="scail-preview-") as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                reference = f"reference-{index:02d}.png"
                poses = f"poses-{index:02d}.npy"
                with Image.open(request["image"]) as image:
                    image.convert("RGB").save(work / "input" / reference)
                prepare_poses(
                    request["control"],
                    work / "input" / poses,
                    work,
                    width=conditioning["width"],
                    height=conditioning["height"],
                    frames=conditioning["length"],
                    fps=graph["16"]["inputs"]["fps"],
                )
                graph["5"]["inputs"]["file"] = poses
                graph["18"]["inputs"]["image"] = reference
                graph["7"]["inputs"]["text"] = request["prompt"]
                graph["14"]["inputs"]["noise_seed"] = request["seed"]
                graph["17"]["inputs"]["filename_prefix"] = f"scail-{index:02d}"
                save_output(server, work, graph, request["output"], save_node="17")


if __name__ == "__main__":
    generate(image_requests(__doc__, with_control=True))
