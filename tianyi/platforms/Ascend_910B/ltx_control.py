"""Run the LTX-Video control graphs with ComfyUI's in-process executor."""

import asyncio
import sys
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch
from uuid import uuid4

import torch
import torch_npu  # noqa: F401

from tianyi.models import comfy_video
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.ltxv import sampler_noise


async def load_nodes(work, plugins):
    import folder_paths
    import nodes
    from app.assets.manager import default_asset_manager
    from server import PromptServer

    for key in ("input", "output", "temp", "user"):
        getattr(folder_paths, f"set_{key}_directory")(str(work / key))
    for folder in (work / "models").iterdir():
        folder_paths.add_model_folder_path(folder.name, str(folder), is_default=True)
    server = PromptServer(asyncio.get_running_loop(), default_asset_manager())
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    for path in plugins:
        if not await nodes.load_custom_node(str(path)):
            raise ImportError(f"Cannot load ComfyUI nodes from {path}")
    return server


async def execute(server, graph):
    import execution
    from comfy.model_management import total_ram

    prompt_id = str(uuid4())
    valid, error, outputs, errors = await execution.validate_prompt(
        prompt_id, graph, None
    )
    if not valid or errors:
        raise ValueError(error or errors)
    # Use the same RAM thresholds as ComfyUI's prompt worker.
    ram = total_ram / 1024
    executor = execution.PromptExecutor(
        server,
        cache_type=execution.CacheType.RAM_PRESSURE,
        cache_args={"ram": min(10, max(2, ram * 0.1)), "ram_inactive": min(128, ram)},
    )
    await executor.execute_async(graph, prompt_id, execute_outputs=outputs)
    if not executor.success:
        raise RuntimeError(executor.status_messages)
    return executor.history_result["outputs"]


def run_graph(worker, graph):
    loop, server = worker
    return loop.run_until_complete(execute(server, graph))


@contextmanager
def local_server(plugins, work, args):
    torch.npu.set_device(0)
    sys.argv[1:] = [
        "--use-pytorch-cross-attention",
        "--front-end-root",
        str(comfy_video.COMFY),
        "--disable-dynamic-vram",
        *args,
    ]
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.k_diffusion.sampling as sampling

    randn_like = torch.randn_like

    def decode_noise(x, *args, **kwargs):
        # CPU VAE draws continue the initial latent's PyTorch 2.6 stream.
        if (
            x.device.type == "cpu"
            and x.ndim == 5
            and x.size(1) == 128
            and not args
            and not kwargs
        ):
            return torch.randn(
                x.shape, generator=torch.default_generator, dtype=x.dtype
            )
        return randn_like(x, *args, **kwargs)

    loop = asyncio.new_event_loop()
    try:
        server = loop.run_until_complete(load_nodes(work, plugins))
        with (
            cpu_generator(),
            patch.object(torch, "randn_like", decode_noise),
            patch.object(sampling, "default_noise_sampler", sampler_noise),
        ):
            yield loop, server
    finally:
        loop.close()


@contextmanager
def control_nodes(module, plugins):
    with (
        patch.object(module, "comfy_server", partial(local_server, plugins)),
        patch.object(comfy_video, "run_graph", run_graph),
    ):
        yield
