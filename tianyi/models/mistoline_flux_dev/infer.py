"""Condition FLUX.1-dev on a PiDiNet outline with the publisher's Misto sampler."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from tianyi_pidinet.pidi import PidiNetDetector
from torch.hub import download_url_to_file, get_dir

from tianyi.models.comfy_video import (
    comfy_server,
    download_weight,
    image_requests,
    prepare_workspace,
    save_output,
)


def download_plugin(source):
    revision = source["revision"]
    cache = Path(get_dir()) / "misto-controlnet-flux" / revision
    for name, digest in source["files"].items():
        target = cache / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/TheMistoAI/MistoControlNet-Flux-dev/{revision}/{name}"
            download_url_to_file(url, str(target), hash_prefix=digest)
    return cache


def prepare_plugin(work, source):
    cache = download_plugin(source)
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / "MistoControlNetFlux").symlink_to(cache, target_is_directory=True)


def load_detector(source, device="cuda:0"):
    weights = Path(download_weight(source))
    return PidiNetDetector.from_pretrained(
        str(weights.parent), filename=weights.name, local_files_only=True
    ).to(device)


def outline(detector, image):
    return detector(
        image,
        detect_resolution=1024,
        image_resolution=1024,
        apply_filter=True,
        output_type="pil",
    ).convert("RGB")


def prepare_edges(requests, directory, source):
    detector = load_detector(source)
    for index, request in enumerate(requests):
        with Image.open(request["image"]) as image:
            outline(detector, image.convert("RGB")).save(
                directory / f"edges-{index:03d}.png"
            )
    del detector
    torch.cuda.empty_cache()


def main(
    *, plugin=prepare_plugin, edges=prepare_edges, server_module=None, server_args=None
):
    requests = image_requests(__doc__)
    model = Path(__file__).parent
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())

    if server_args is None:
        server_args = config["server_args"]

    with TemporaryDirectory(prefix="mistoline-") as tmp:
        work = Path(tmp)
        prepare_workspace(work, config["models"])
        plugin(work, config["plugin"])
        edges(requests, work / "input", config["edge_detector"])
        with comfy_server(
            work,
            ["--base-directory", str(work), *server_args],
            server_module=server_module,
        ) as server:
            for index, request in enumerate(requests):
                graph["4"]["inputs"]["image"] = f"edges-{index:03d}.png"
                graph["5"]["inputs"].update(
                    clip_l=request["prompt"], t5xxl=request["prompt"]
                )
                graph["9"]["inputs"]["seed"] = request["seed"]
                graph["10"]["inputs"]["filename_prefix"] = f"mistoline-{index:03d}"
                save_output(server, work, graph, request["output"], save_node="10")


if __name__ == "__main__":
    main()
