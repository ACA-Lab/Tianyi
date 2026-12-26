"""Run the native LTX image-to-video workflows with MLU weight offload."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tianyi.models.comfy_video import (
    comfy_server,
    image_requests,
    prepare_workspace,
    save_output,
)


def headless_server(work, config):
    frontend = work / "web"
    frontend.mkdir()
    config["server_args"].extend(("--front-end-root", frontend))


def prepare_native_server(work, config):
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


def prepare_gguf_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / "ComfyUI-GGUF").symlink_to(
        Path("/opt/tianyi/ltx-distilled-gguf/custom_nodes/GGUF"),
        target_is_directory=True,
    )
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


def prepare_ancestral_gguf_server(work, config, *, nodes="ltx_ancestral_nodes.py"):
    prepare_gguf_server(work, config)
    if os.environ.get("TIANYI_MLU_LTX_ROPE") == "1":
        config["server_args"].extend(
            ("--disable-dynamic-vram", "--use-pytorch-cross-attention")
        )
    (work / "custom_nodes" / "ltx_sampling.py").symlink_to(
        Path(__file__).parent / nodes
    )


def run(
    model,
    description,
    *,
    image_node,
    format_prompt=str,
    server_args=(),
    prepare_image=None,
    config_overrides=None,
    node_overrides=None,
    server_module=None,
):
    requests = image_requests(description)
    config = json.loads((model / "config.json").read_text())
    if config_overrides:
        config.update(config_overrides)
    graph = json.loads((model / "workflow.json").read_text())
    for key, fields in (node_overrides or {}).items():
        graph[key].update(fields)
    with TemporaryDirectory(prefix="ltx23-") as directory:
        work = Path(directory)
        prepare_workspace(
            work, config["models"], custom_nodes=config.get("custom_nodes")
        )
        audio = config.get("reference_audio")
        if isinstance(audio, str):
            (work / "input" / audio).symlink_to(model / audio)
        elif audio:
            from torch.hub import download_url_to_file

            download_url_to_file(
                audio["url"], work / "input" / audio["filename"], audio["sha256"]
            )
        config["server_args"].extend(server_args)
        headless_server(work, config)
        budget = work / "weight_budget"
        budgets = config.get("weight_budget_mib")
        if budgets:
            os.environ["TIANYI_LTX_WEIGHT_BUDGET"] = str(budget)
        with comfy_server(
            work, config["server_args"], server_module=server_module
        ) as server:
            for index, request in enumerate(requests):
                if budgets:
                    budget.write_text(str(int(budgets[min(index, 1)] * 1024**2)))
                name = f"input-{index:03d}.png"
                with Image.open(request["image"]) as source:
                    image = source.convert("RGB")
                    if prepare_image:
                        image = prepare_image(image, request)
                    image.save(work / "input" / name)
                graph[image_node]["inputs"]["image"] = name
                graph["5"]["inputs"]["text"] = config.get(
                    "prompt_prefix", ""
                ) + format_prompt(request["prompt"])
                graph["12"]["inputs"]["noise_seed"] = request["seed"]
                graph["21"]["inputs"]["filename_prefix"] = f"video-{index:03d}"
                save_output(server, work, graph, request["output"])


def run_fp8(model, description):
    models = Path(__file__).resolve().parents[2] / "models"
    run(
        models / model,
        description,
        image_node="24",
        server_args=("--disable-dynamic-vram", "--use-pytorch-cross-attention"),
    )
