"""Run city96 GGUF workflows for Stable Diffusion 3.5 on MLU590."""

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory

import torch

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.platforms.MLU_590.comfy_0185 import LocalServer
from tianyi.platforms.MLU_590.precision import set_precision


def configure_device():
    from comfy import model_management as management

    native_bf16 = management.should_use_bf16

    def should_use_bf16(device=None, *args, **kwargs):
        device = (
            management.get_torch_device() if device is None else torch.device(device)
        )
        if device.type == "mlu":
            return (
                not management.FORCE_FP32
                and not management.cpu_mode()
                and torch.mlu.get_device_properties(device).major > 3
            )
        return native_bf16(device, *args, **kwargs)

    management.should_use_bf16 = should_use_bf16
    management.synchronize = torch.mlu.synchronize


def configure_comfy():
    from comfy import model_management as management
    from comfy.ldm.modules.diffusionmodules.mmdit import RMSNorm

    configure_device()
    native_rms_norm = RMSNorm.forward

    def rms_norm(module, value):
        if value.device.type != "mlu" or value.dtype != torch.float16:
            return native_rms_norm(module, value)
        # Use the FP16 epsilon and cast before applying the original norm weight.
        eps = torch.finfo(value.dtype).eps
        if module.eps is not None:
            eps = unpack("<e", pack("<e", module.eps))[0]
        fp32 = value.float()
        result = fp32.mul(
            torch.rsqrt(torch.pow(fp32, 2).mean(-1, keepdim=True).add_(eps))
        ).half()
        if module.weight is not None:
            weight = management.cast_to(
                module.weight, dtype=value.dtype, device=value.device
            )
            result = result.mul(weight)
        return result

    RMSNorm.forward = rms_norm


async def load_nodes(
    work,
    folders,
    extra_nodes,
    *,
    configure=configure_comfy,
    modules=("nodes_sd3.py", "nodes_model_advanced.py"),
):
    from comfy import options

    options.enable_args_parsing()
    previous_triton = sys.modules.get("triton")
    sys.modules["triton"] = None
    try:
        import comfy_kitchen  # noqa: F401
    finally:
        if previous_triton is None:
            sys.modules.pop("triton", None)
        else:
            sys.modules["triton"] = previous_triton

    configure()

    import folder_paths
    import nodes

    for name in ("input", "output", "temp", "user"):
        getattr(folder_paths, f"set_{name}_directory")(str(work / name))
    for folder in folders:
        folder_paths.add_model_folder_path(
            folder, str(work / "models" / folder), is_default=True
        )

    extras = Path(os.environ["TIANYI_COMFY_ROOT"]) / "comfy_extras"
    for filename in modules:
        if not await nodes.load_custom_node(
            str(extras / filename), module_parent="comfy_extras"
        ):
            raise RuntimeError(f"Could not load {filename}")
    nodes.NODE_CLASS_MAPPINGS.update(extra_nodes or {})
    plugin = os.environ["TIANYI_CITY96_GGUF"]
    if not await nodes.load_custom_node(plugin):
        raise RuntimeError(f"Could not load GGUF nodes from {plugin}")


def create_executor():
    import execution
    from comfy import model_management

    ram = model_management.total_ram / 1024.0
    return execution.PromptExecutor(
        LocalServer(),
        cache_type=execution.CacheType.RAM_PRESSURE,
        cache_args={
            "lru": 0,
            "ram": min(10.0, max(2.0, ram * 0.1)),
            "ram_inactive": min(128.0, ram),
        },
    )


def generate(requests, work, graph, config, *, extra_nodes=None):
    sys.argv = [
        sys.argv[0],
        "--disable-auto-launch",
        "--disable-api-nodes",
        *config["server_args"],
    ]
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    set_precision()
    asyncio.run(
        load_nodes(work, {spec["folder"] for spec in config["models"]}, extra_nodes)
    )

    import execution

    executor = create_executor()
    for index, request in enumerate(requests):
        prefix = f"image-{index:05d}"
        graph["4"]["inputs"]["text"] = request["prompt"]
        graph["7"]["inputs"]["seed"] = request["seed"]
        graph["9"]["inputs"]["filename_prefix"] = prefix
        valid, error, targets, _ = asyncio.run(
            execution.validate_prompt(prefix, graph, None)
        )
        if not valid:
            raise ValueError(error)
        executor.execute(graph, prefix, {}, targets)
        if not executor.success:
            raise RuntimeError(str(executor.status_messages))
        (saved,) = executor.history_result["outputs"]["9"]["images"]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work / "output" / saved["subfolder"] / saved["filename"], output)


def run(model, config_path, description, *, extra_nodes=None):
    requests = text_requests(description)
    config = json.loads((model / "config.json").read_text())
    sources = json.loads(config_path.read_text())["sources"]
    config["models"] = [
        sources.get(spec["folder"] + "/" + spec["filename"], spec)
        for spec in config["models"]
    ]
    graph = json.loads((model / "workflow.json").read_text())
    with TemporaryDirectory(prefix="sd35-gguf-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        generate(requests, work, graph, config, extra_nodes=extra_nodes)
