"""Animate a reference image with SteadyDancer Q6_K and an X-Dance pose video."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).parent


def generate(requests):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        prepare_workspace(work, config["models"])
        with comfy_server(work, ["--reserve-vram", "2"]) as server:
            for position, request in enumerate(requests):
                image = f"reference_{position:02d}.png"
                pose = f"pose_{position:02d}.mp4"
                shutil.copyfile(request["image"], work / "input" / image)
                shutil.copyfile(request["pose"], work / "input" / pose)
                graph["3"]["inputs"]["positive_prompt"] = request["prompt"]
                graph["5"]["inputs"]["image"] = image
                graph["7"]["inputs"]["num_frames"] = request["frames"]
                for node in ("8", "9"):
                    graph[node]["inputs"].update(
                        video=pose, frame_load_cap=request["frames"]
                    )
                graph["13"]["inputs"]["seed"] = request["seed"]
                graph["15"]["inputs"]["filename_prefix"] = (
                    f"steadydancer_{position:02d}"
                )
                save_output(
                    server,
                    work,
                    graph,
                    request["output"],
                    save_node="15",
                    output_key="gifs",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    args = parser.parse_args()
    generate(json.loads(line) for line in args.requests.read_text().splitlines())


if __name__ == "__main__":
    main()
