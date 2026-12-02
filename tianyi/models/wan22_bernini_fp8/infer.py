"""Generate image-conditioned videos with the two Bernini FP8 experts."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from huggingface_hub import hf_hub_url
from PIL import Image
from torch.hub import get_dir

from tianyi.models.comfy_video import (
    comfy_server,
    download_weight,
    prepare_workspace,
    run_graph,
)
from tianyi.models.video_diffusion import write_video

HERE = Path(__file__).resolve().parent


def resolve_weight(spec):
    if "tensor_file_bytes" not in spec:
        return download_weight(spec)
    # The two published experts include trailing bytes after the last tensor.
    dest = Path(get_dir()) / "bernini" / spec["revision"] / spec["filename"]
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url(spec["repo_id"], spec["filename"], revision=spec["revision"])
    with TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / dest.name
        digest = hashlib.sha256()
        remaining = spec["tensor_file_bytes"]
        with urlopen(url) as source, part.open("wb") as output:
            while remaining:
                chunk = source.read(min(8 * 1024**2, remaining))
                if not chunk:
                    raise EOFError(f"Incomplete checkpoint: {spec['filename']}")
                output.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
        if digest.hexdigest() != spec["tensor_file_sha256"]:
            raise ValueError(
                f"Checkpoint differs from the archived expert: {dest.name}"
            )
        part.replace(dest)
    return dest


def generate(requests):
    config = json.loads((HERE / "config.json").read_text())
    graph = json.loads((HERE / "workflow.json").read_text())
    with TemporaryDirectory(prefix="bernini-") as tmp:
        work = Path(tmp)
        prepare_workspace(work, config["models"], resolve_weight)
        with comfy_server(work, config["server_args"]) as server:
            for i, request in enumerate(requests):
                name = f"input-{i:03d}.png"
                with Image.open(request["image"]) as image:
                    image.convert("RGB").save(work / "input" / name)
                graph["14"]["inputs"]["image"] = name
                graph["2"]["inputs"]["text"] = request["prompt"]
                graph["10"]["inputs"]["noise_seed"] = request["seed"]
                graph["13"]["inputs"]["filename_prefix"] = f"clip-{i:03d}"
                files = run_graph(server, graph)["13"]["images"]
                frames = []
                for entry in files:
                    path = work / "output" / entry["subfolder"] / entry["filename"]
                    with Image.open(path) as frame:
                        frames.append(frame.convert("RGB"))
                output = Path(request["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                write_video(frames, output, config["fps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--requests", type=Path)
    group.add_argument("--image", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.prompt and args.output:
        requests = [vars(args)]
    else:
        parser.error("--image requires --prompt and --output")
    generate(requests)


if __name__ == "__main__":
    main()
