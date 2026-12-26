"""Generate a speech-driven Bernini-R video from a portrait and speaker mask."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).resolve().parent


def main(
    *, prepare_server=None, server_module=None, extra_server_args=(), ffmpeg="ffmpeg"
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    with TemporaryDirectory(prefix="bernini-s2v-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        if prepare_server is not None:
            prepare_server(work, config)
        for node, field, path, name in (
            ("9", "audio", args.audio, "speech"),
            ("12", "image", args.mask, "speaker-mask"),
            ("13", "image", args.image, "reference"),
        ):
            filename = name + path.suffix
            shutil.copyfile(path, work / "input" / filename)
            graph[node]["inputs"][field] = filename
        if args.prompt is not None:
            graph["7"]["inputs"]["text"] = args.prompt
        graph["15"]["inputs"]["noise_seed"] = args.seed
        silent = work / "silent.mp4"
        with comfy_server(
            work,
            [*config["server_args"], *extra_server_args],
            server_module=server_module,
        ) as server:
            save_output(server, work, graph, silent, save_node="19")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                silent,
                "-i",
                args.audio,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                args.output,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
