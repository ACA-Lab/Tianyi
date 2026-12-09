"""Animate a reference image from an RGB driving clip with SCAIL-2 on MLU590."""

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
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_driving_batch(video, dest, work, *, width, height, frames, fps):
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
        batch = []
        for path in paths:
            with Image.open(path) as image:
                batch.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)
        np.save(dest, np.stack(batch))


def generate(model, requests):
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    nodes = config["workflow_nodes"]
    conditioning = graph[nodes["conditioning"]]["inputs"]
    with TemporaryDirectory(prefix="scail-") as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        prepare_gguf_server(work, config)
        with comfy_server(
            work,
            config["server_args"],
            server_module="tianyi.platforms.MLU_590.scail2_q6_k.server",
        ) as server:
            for index, request in enumerate(requests):
                reference = f"reference-{index:02d}.png"
                driving = f"driving-{index:02d}.npy"
                with Image.open(request["image"]) as image:
                    image.convert("RGB").save(work / "input" / reference)
                prepare_driving_batch(
                    request["control"],
                    work / "input" / driving,
                    work,
                    width=conditioning["width"],
                    height=conditioning["height"],
                    frames=conditioning["length"],
                    fps=graph[nodes["video"]]["inputs"]["fps"],
                )
                graph[nodes["control"]]["inputs"]["file"] = driving
                graph[nodes["image"]]["inputs"]["image"] = reference
                graph[nodes["prompt"]]["inputs"]["text"] = request["prompt"]
                graph[nodes["sampler"]]["inputs"][nodes["seed_key"]] = request["seed"]
                graph[nodes["save"]]["inputs"]["filename_prefix"] = f"scail-{index:02d}"
                save_output(
                    server, work, graph, request["output"], save_node=nodes["save"]
                )


if __name__ == "__main__":
    generate(
        Path(__file__).resolve().parent, image_requests(__doc__, with_control=True)
    )
