"""Animate a reference image with a SCAIL Preview pose video on MLU590."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import (
    comfy_server,
    image_requests,
    prepare_workspace,
    save_output,
)
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL_DIR = Path(__file__).resolve().parent
POSE_FILTER = (
    "fps=16,scale=480:832:force_original_aspect_ratio=decrease,"
    "pad=480:832:(ow-iw)/2:(oh-ih)/2:color=black"
)


def extract_pose(video, directory):
    directory.mkdir()
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video,
            "-vf",
            POSE_FILTER,
            "-frames:v",
            "33",
            "-start_number",
            "0",
            directory / "frame_%03d.png",
        ],
        check=True,
    )


def main():
    requests = image_requests(__doc__, with_control=True)
    config = json.loads((MODEL_DIR / "config.json").read_text())
    graph = json.loads((MODEL_DIR / "workflow.json").read_text())
    with TemporaryDirectory(prefix="scail-preview-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        prepare_gguf_server(work, config)
        (work / "custom_nodes" / "scail_preview_pose").symlink_to(
            MODEL_DIR / "pose_node", target_is_directory=True
        )
        with comfy_server(
            work,
            config["server_args"],
            server_module="tianyi.platforms.MLU_590.scail_preview_q4_k_m.server",
        ) as server:
            for index, request in enumerate(requests):
                pose = work / "input" / f"pose-{index:03d}"
                extract_pose(request["control"], pose)
                graph["5"]["inputs"].update(
                    directory=str(pose), reference=str(Path(request["image"]).resolve())
                )
                graph["7"]["inputs"]["text"] = request["prompt"]
                graph["14"]["inputs"]["noise_seed"] = request["seed"]
                save_output(server, work, graph, request["output"], save_node="17")


if __name__ == "__main__":
    main()
