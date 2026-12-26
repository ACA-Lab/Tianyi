"""Execute text-to-image graphs with the local ComfyUI executor."""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, get_args, get_origin, get_type_hints

import torch
import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import prepare_workspace, text_requests


def install_schema_compat():
    infer_schema = torch.library.infer_schema

    def compatible_schema(fn, mutates_args=(), **kwargs):
        try:
            hints = get_type_hints(fn)
        except (NameError, TypeError):
            hints = {}
        for name, hint in hints.items():
            if get_origin(hint) is list:
                fn.__annotations__[name] = List[get_args(hint)[0]]
        return infer_schema(fn, mutates_args=mutates_args, **kwargs)

    torch.library.infer_schema = compatible_schema


class LocalServer:
    client_id = None
    last_node_id = None

    def send_sync(self, *args, **kwargs):
        pass


def generate(
    requests, work, graph, model_folders, prompt_node, seed_node, save_node, configure
):
    sys.argv = [sys.argv[0], "--disable-auto-launch"]
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    install_schema_compat()

    import execution
    import folder_paths
    import nodes

    for name in ("input", "output", "temp", "user"):
        getattr(folder_paths, f"set_{name}_directory")(str(work / name))
    for folder in model_folders:
        folder_paths.folder_names_and_paths[folder] = (
            [str(work / "models" / folder)],
            {".ckpt", ".safetensors"},
        )
    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
    configure()
    cache_args = {"lru": 0, "ram": 16.0, "ram_inactive": 0.0}
    executor = execution.PromptExecutor(LocalServer(), cache_args=cache_args)
    seed_nodes = (seed_node,) if isinstance(seed_node, str) else seed_node
    for index, request in enumerate(requests):
        prefix = f"image-{index:05d}"
        graph[prompt_node]["inputs"]["text"] = request["prompt"]
        for node in seed_nodes:
            graph[node]["inputs"]["seed"] = request["seed"]
        graph[save_node]["inputs"]["filename_prefix"] = prefix
        executor.execute(graph, prefix, {}, [save_node])
        torch.mlu.synchronize()
        if not executor.success:
            raise RuntimeError(str(executor.status_messages))

        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        (source,) = (work / "output").glob(f"{prefix}_*.png")
        shutil.move(source, output)


def run_workflow(model, description, *, prompt_node, seed_node, save_node, configure):
    requests = text_requests(description)
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    folders = {spec["folder"] for spec in config["models"]}
    with TemporaryDirectory(prefix="comfy-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        generate(
            requests, work, graph, folders, prompt_node, seed_node, save_node, configure
        )
