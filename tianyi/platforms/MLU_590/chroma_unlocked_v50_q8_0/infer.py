"""Run the Chroma Unlocked Q8_0 workflow on MLU590."""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sd35_gguf import (
    configure_device,
    create_executor,
    load_nodes,
)

MODEL = Path(__file__).resolve().parents[3] / "models/chroma_unlocked_v50_q8_0"


def configure():
    from comfy import model_management

    configure_device()
    native = model_management.supports_fp64

    def supports_fp64(device=None):
        if device is not None and torch.device(device).type == "mlu":
            return False
        return native(device)

    model_management.supports_fp64 = supports_fp64


def split_gguf_bias():
    import nodes

    loader = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]
    linear = sys.modules[loader.__module__].GGMLOps.Linear
    native = linear.forward_ggml_cast_weights

    def project(layer, input):
        if (
            input.device.type != "mlu"
            or input.dtype != torch.float16
            or layer.bias is None
        ):
            return native(layer, input)
        # Let city96 dequantize the weights, then round the product before bias.
        weight, bias = layer.cast_bias_weight(input)
        return torch.nn.functional.linear(input, weight).add_(bias)

    linear.forward_ggml_cast_weights = project


def generate(work, requests):
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    prepare_workspace(work, config["models"])
    sys.argv = [sys.argv[0], "--disable-auto-launch", *config["server_args"]]
    torch.set_num_threads(8)
    set_precision()
    asyncio.run(
        load_nodes(
            work,
            {spec["folder"] for spec in config["models"]},
            None,
            configure=configure,
            modules=("nodes_cond.py", "nodes_custom_sampler.py", "nodes_sd3.py"),
        )
    )
    split_gguf_bias()
    executor = create_executor()
    for index, request in enumerate(requests):
        prefix = f"image-{index:05d}"
        graph["74"]["inputs"]["text"] = request["prompt"]
        graph["68"]["inputs"]["noise_seed"] = request["seed"]
        graph["81"]["inputs"]["filename_prefix"] = prefix
        executor.execute(graph, prefix, {}, ["81"])
        if not executor.success:
            raise RuntimeError(str(executor.status_messages))
        (saved,) = executor.history_result["outputs"]["81"]["images"]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work / "output" / saved["subfolder"] / saved["filename"], output)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        generate(Path(directory), text_requests(__doc__))
