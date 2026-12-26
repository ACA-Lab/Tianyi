"""Run LTX-Video 0.9.7 IC-LoRA workflows conditioned on static control clips."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tianyi.models.comfy_video import (
    comfy_server,
    image_requests,
    prepare_workspace,
    save_output,
)


def crop_reference(path):
    with Image.open(path) as image:
        width, height = 906, 512
        image = image.convert("RGB")
        scale = max(width / image.width, height / image.height)
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)),
            Image.Resampling.BILINEAR,
        )
        left, top = (image.width - width) // 2, (image.height - height) // 2
        return image.crop((left, top, left + width, top + height))


def run_control_workflow(
    model_dir,
    description,
    prepare_controls,
    *,
    prepare_server=None,
    custom_nodes=None,
    server_args=None,
):
    requests = image_requests(description)
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory() as directory:
        work = Path(directory)
        if prepare_server:
            prepare_server(work, config)
        prepare_workspace(
            work,
            config["models"],
            custom_nodes=custom_nodes or config.get("custom_nodes"),
        )
        controls = prepare_controls(requests, work / "input", config)
        with comfy_server(work, server_args or config["server_args"]) as server:
            for index, (request, (reference, clip)) in enumerate(
                zip(requests, controls, strict=True)
            ):
                if reference:
                    graph["1960"]["inputs"]["image"] = reference.name
                graph["2079"]["inputs"]["video"] = clip.name
                graph["6"]["inputs"]["text"] = request["prompt"]
                graph["1507"]["inputs"]["noise_seed"] = request["seed"]
                graph["2117"]["inputs"]["seed"] = request["seed"]
                graph["1973"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
                save_output(
                    server,
                    work,
                    graph,
                    request["output"],
                    save_node="1973",
                    output_key="gifs",
                )
