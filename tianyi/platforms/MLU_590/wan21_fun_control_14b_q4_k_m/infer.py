"""Generate a video with Wan2.1 Fun Control 14B Q4_K_M on MLU590."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL_DIR = (
    Path(__file__).resolve().parents[3] / "models" / "wan21_fun_control_14b_q4_k_m"
)


def main():
    graph = json.loads((MODEL_DIR / "workflow.json").read_text())
    config = json.loads((MODEL_DIR / "config.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--control", type=Path)
    source.add_argument("--control-url", help="HTTPS URL of the control MP4")
    parser.add_argument("--prompt", default=graph["5"]["inputs"]["text"])
    parser.add_argument("--seed", type=int, default=graph["9"]["inputs"]["seed"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    graph["5"]["inputs"]["text"] = args.prompt
    graph["9"]["inputs"]["seed"] = args.seed
    with TemporaryDirectory(prefix="wan-fun-control-") as directory:
        work = Path(directory)
        prepare_workspace(
            work, config["models"], custom_nodes="/opt/tianyi/comfy-gguf/custom_nodes"
        )
        headless_server(work, config)
        control = work / "input" / graph["4"]["inputs"]["file"]
        if args.control_url:
            with (
                urlopen(args.control_url, timeout=60) as response,
                control.open("wb") as file,
            ):
                shutil.copyfileobj(response, file)
        else:
            shutil.copyfile(args.control, control)
        with comfy_server(
            work,
            config["server_args"],
            server_module="tianyi.platforms.MLU_590.wan21_fun_control_14b_q4_k_m.server",
        ) as server:
            save_output(server, work, graph, args.output, save_node="11")


if __name__ == "__main__":
    main()
