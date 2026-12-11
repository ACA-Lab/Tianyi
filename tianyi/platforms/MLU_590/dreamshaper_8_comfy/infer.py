"""Generate images with the DreamShaper 8 ComfyUI workflow on MLU590."""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.platforms.MLU_590.group_norm import affine_group_norm
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan14b_t2v_fusionix_fp16.server import enable_mlu_streams

MODEL = Path(__file__).resolve().parents[3] / "models/dreamshaper_8_comfy"
NATIVE_GROUP_NORM = torch.nn.functional.group_norm


class LocalServer:
    client_id = None
    last_node_id = None
    last_prompt_id = None

    def send_sync(self, *args, **kwargs):
        pass


def fp16_group_norm(value, groups, weight=None, bias=None, eps=1e-5):
    if (
        value.device.type != "mlu"
        or value.ndim != 4
        or value.dtype != torch.float16
        or weight is None
        or bias is None
        or weight.dtype != value.dtype
        or bias.dtype != value.dtype
        or weight.device != value.device
        or bias.device != value.device
    ):
        return NATIVE_GROUP_NORM(value, groups, weight, bias, eps)
    affine = SimpleNamespace(num_groups=groups, weight=weight, bias=bias)
    return affine_group_norm(affine, unpack("e", pack("e", eps))[0], value)


def configure_comfy(management):
    original_bf16 = management.should_use_bf16
    original_fp64 = management.supports_fp64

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
        return original_bf16(device, *args, **kwargs)

    def supports_fp64(device=None):
        device = (
            management.get_torch_device() if device is None else torch.device(device)
        )
        return device.type != "mlu" and original_fp64(device)

    management.should_use_bf16 = should_use_bf16
    management.supports_fp64 = supports_fp64
    enable_mlu_streams(management)


def generate(requests, work, graph):
    sys.argv = [
        sys.argv[0],
        "--disable-api-nodes",
        "--disable-cuda-malloc",
        "--reserve-vram",
        "4",
        "--disable-dynamic-vram",
        "--async-offload",
        "2",
        "--cache-ram",
        "10",
        "128",
    ]
    torch.set_num_threads(8)
    set_precision()

    from comfy import options

    options.enable_args_parsing()
    # The unused CUDA Triton backend autotunes kernels at import time.
    previous_triton = sys.modules.get("triton")
    sys.modules["triton"] = None
    try:
        import comfy_kitchen  # noqa: F401
    finally:
        if previous_triton is None:
            sys.modules.pop("triton", None)
        else:
            sys.modules["triton"] = previous_triton

    import execution
    import folder_paths
    import server
    from comfy import model_management

    configure_comfy(model_management)
    for name in ("input", "output", "temp", "user"):
        getattr(folder_paths, f"set_{name}_directory")(str(work / name))
    folder_paths.add_model_folder_path(
        "checkpoints", str(work / "models/checkpoints"), is_default=True
    )
    transport = LocalServer()
    server.PromptServer.instance = transport
    executor = execution.PromptExecutor(
        transport,
        cache_type=execution.CacheType.RAM_PRESSURE,
        cache_args={"lru": 0, "ram": 10.0, "ram_inactive": 128.0},
    )
    for index, request in enumerate(requests):
        prefix = f"image-{index:05d}"
        graph["3"]["inputs"]["text"] = request["prompt"]
        graph["6"]["inputs"]["seed"] = request["seed"]
        graph["8"]["inputs"]["filename_prefix"] = prefix
        valid, error, targets, _ = asyncio.run(
            execution.validate_prompt(prefix, graph, None)
        )
        if not valid:
            raise ValueError(error)
        with patch.object(torch.nn.functional, "group_norm", fp16_group_norm):
            executor.execute(graph, prefix, {}, targets)
        if not executor.success:
            raise RuntimeError(str(executor.status_messages))
        (saved,) = executor.history_result["outputs"]["8"]["images"]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work / "output" / saved["subfolder"] / saved["filename"], output)


def main():
    requests = text_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    with TemporaryDirectory(prefix="dreamshaper-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        generate(requests, work, graph)


if __name__ == "__main__":
    main()
