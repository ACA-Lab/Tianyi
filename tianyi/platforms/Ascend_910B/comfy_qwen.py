"""Configure ComfyUI for Qwen-Image workflows on Ascend 910B."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.comfy_klein import render
from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.device import use_fp32


def configure(extra_args=()):
    use_fp32()
    torch.set_num_threads(4)
    sys.argv[1:] = [
        "--disable-dynamic-vram",
        "--use-pytorch-cross-attention",
        "--disable-pinned-memory",
        *extra_args,
    ]
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management as mm

    supports_fp64 = mm.supports_fp64

    def supports_double(device=None):
        return getattr(device, "type", None) != "npu" and supports_fp64(device)

    mm.supports_fp64 = supports_double
    import comfy.ldm.flux.math as flux

    flux.apply_rope1 = flux._apply_rope1
    flux.apply_rope = flux._apply_rope


def node_lookup():
    import nodes
    from comfy_extras.nodes_cfg import CFGNorm
    from comfy_extras.nodes_hunyuan import EmptyHunyuanLatentVideo
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_post_processing import ImageScaleToTotalPixels
    from comfy_extras.nodes_qwen import (
        TextEncodeQwenImageEdit,
        TextEncodeQwenImageEditPlus,
    )

    classes = nodes.NODE_CLASS_MAPPINGS.copy()
    for node in (
        CFGNorm,
        ModelSamplingAuraFlow,
        ImageScaleToTotalPixels,
        EmptyHunyuanLatentVideo,
        TextEncodeQwenImageEdit,
        TextEncodeQwenImageEditPlus,
    ):
        classes[node.__name__] = node
    return classes


def main(
    name,
    image_nodes,
    save_node,
    *,
    prompt_node="11",
    prompt_field="prompt",
    seed_node="14",
    prepare_image=None,
    plugin=None,
    extra_args=(),
):
    if image_nodes:
        requests = read_requests(
            __doc__, image_count=len(image_nodes) if len(image_nodes) > 1 else None
        )
    else:
        requests = text_requests(__doc__)
        prompt_field = "text"
    configure(extra_args)
    import folder_paths

    directory = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((directory / "config.json").read_text())
    graph = json.loads((directory / "workflow.json").read_text())
    for node in graph.values():
        if node["class_type"] == "ImageScaleToTotalPixels":
            node["inputs"].setdefault("resolution_steps", 1)

    classes = node_lookup()
    if plugin:
        classes.update(plugin())
    models = {}
    with TemporaryDirectory() as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"])
        folder_paths.set_input_directory(str(work / "input"))
        for folder in (work / "models").iterdir():
            folder_paths.add_model_folder_path(
                folder.name, str(folder), is_default=True
            )

        for request in requests:
            images = (
                [request["image"]]
                if len(image_nodes) == 1
                else request.get("image", ())
            )
            for key, source in zip(image_nodes, images, strict=True):
                filename = f"input-{key}.png"
                with Image.open(source) as image:
                    image = image.convert("RGB")
                    if prepare_image:
                        image = prepare_image(image, request)
                    image.save(work / "input" / filename)
                graph[key]["inputs"]["image"] = filename
            graph[prompt_node]["inputs"][prompt_field] = (
                config.get("prompt_prefix", "") + request["prompt"]
            )
            graph[seed_node]["inputs"]["seed"] = request["seed"]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            render(graph, classes.__getitem__, models, save_node=save_node).save(output)


def decode_weights(loader, plugin, filename):
    """Decode the fixed GGUF matrices once before ComfyUI starts offloading."""

    def load(path, *args, **kwargs):
        result = loader(path, *args, **kwargs)
        if Path(path).name != filename:
            return result

        weights = result[0]
        for key, value in weights.items():
            kind = getattr(value, "tensor_type", None)
            if kind is None or kind.name not in {"Q4_K", "Q5_K", "Q6_K"}:
                continue
            if value.patches or not key.endswith(".weight"):
                raise ValueError(f"Expected an unpatched GGUF weight at {key}")
            tensor = plugin.dequantize_tensor(value.to("npu:0"), torch.bfloat16, None)
            if isinstance(tensor, plugin.GGMLTensor):
                tensor = torch.Tensor(tensor)
            weights[key] = tensor.cpu()
        torch.npu.empty_cache()
        return result

    return load


def gguf_nodes(filename=None):
    import comfy.model_management as mm
    from comfy.supported_models import QwenImage
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage
    from gguf_nodes import NODE_CLASS_MAPPINGS, loader, nodes

    install()
    if (
        mm.unet_dtype(supported_dtypes=QwenImage.supported_inference_dtypes)
        != torch.bfloat16
    ):
        raise RuntimeError("Qwen-Image GGUF requires a BF16 denoiser")
    if filename is not None:
        nodes.gguf_sd_loader = decode_weights(nodes.gguf_sd_loader, loader, filename)
    return {**NODE_CLASS_MAPPINGS, "EmptySD3LatentImage": EmptySD3LatentImage}
