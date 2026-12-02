"""Generate Fable 5 vintage illustrations with the LTX 2.3 video workflow."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from torch.hub import download_url_to_file, get_dir

from tianyi.models.ltx_comfy import comfy_server, prepare_workspace, save_clip

HERE = Path(__file__).resolve().parent


def generate(requests):
    config = json.loads((HERE / "config.json").read_text())
    style = config["style_lora"]
    checkpoint = Path(get_dir()) / "civitai" / style["sha256"] / style["filename"]
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(style["url"], str(checkpoint), hash_prefix=style["sha256"])
    graph = json.loads((HERE / "workflow.json").read_text())
    with TemporaryDirectory(prefix="fable-") as tmp:
        work = Path(tmp)
        prepare_workspace(work, config["models"])
        (work / "models" / "loras" / style["filename"]).symlink_to(checkpoint)
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                graph["5"]["inputs"]["text"] = request["prompt"]
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
                save_clip(server, work, graph, request["output"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --output")
    generate(requests)


if __name__ == "__main__":
    main()
