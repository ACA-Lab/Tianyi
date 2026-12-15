"""Generate a Chinese drama clip from 89 Canny guides on MetaX C500."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_chinese_drama_canny"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guides", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["5"]["inputs"]["text"] = args.prompt
    graph["12"]["inputs"]["noise_seed"] = args.seed
    server_args = [
        *config["server_args"],
        "--disable-triton-backend",
        "--disable-dynamic-vram",
        "--disable-all-custom-nodes",
        "--whitelist-custom-nodes",
        "LTXVideoDecode",
        "deblur",
    ]
    with TemporaryDirectory(prefix="ltx-canny-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        shutil.copytree(args.guides, work / "input" / graph["24"]["inputs"]["folder"])
        with comfy_server(work, server_args) as server:
            save_output(server, work, graph, args.output)


if __name__ == "__main__":
    main()
