"""Execute the native two-stage ComfyUI workflow for LTX-Video 0.9.8."""

import asyncio
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.extra_config import load_extra_path_config

from tianyi.models.comfy_video import image_requests, prepare_workspace


async def generate(work, graph, requests):
    import execution
    import folder_paths
    import nodes
    from server import PromptServer

    folder_paths.set_input_directory(str(work / "input"))
    folder_paths.set_output_directory(str(work / "output"))
    folder_paths.set_temp_directory(str(work / "temp"))
    folder_paths.set_user_directory(str(work / "user"))
    load_extra_path_config(work / "paths.yaml")
    service = PromptServer(asyncio.get_running_loop())
    nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    for name in ("LTXVideo", "KJNodes", "VideoHelperSuite"):
        if not nodes.load_custom_node(
            str(Path(folder_paths.base_path) / "custom_nodes" / name)
        ):
            raise ImportError(f"Could not load ComfyUI node package {name}")

    for index, row in enumerate(requests):
        source = Path(row["image"])
        image_name = f"reference-{index}{source.suffix}"
        shutil.copyfile(source, work / "input" / image_name)
        graph["1206"]["inputs"]["image"] = image_name
        graph["6"]["inputs"]["text"] = row["prompt"]
        for node in ("1507", "1598"):
            graph[node]["inputs"]["noise_seed"] = row["seed"]
        graph["1599"]["inputs"]["filename_prefix"] = f"video-{index}"
        prompt_id = f"ltx-{index}"
        valid, error, outputs, errors = await execution.validate_prompt(
            prompt_id, graph
        )
        if not valid:
            raise ValueError(f"Invalid LTX workflow: {error}, {errors}")
        executor = execution.PromptExecutor(service)
        await executor.execute_async(graph, prompt_id, execute_outputs=outputs)
        if not executor.success:
            raise RuntimeError(str(executor.status_messages))
        video = executor.history_result["outputs"]["1599"]["gifs"][0]
        dest = Path(row["output"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "output" / video["subfolder"] / video["filename"], dest)


def run(model_dir, description):
    import torch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    requests = image_requests(description)
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory(prefix="ltx098-") as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"])
        asyncio.run(generate(work, graph, requests))
