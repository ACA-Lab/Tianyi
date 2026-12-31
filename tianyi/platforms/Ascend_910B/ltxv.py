"""Run the LTX-Video image-to-video graph with ComfyUI's GGUF loader."""

import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

from tianyi.models.comfy_video import image_requests, prepare_workspace
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.Ascend_910B.comfy_klein import configure_nodes, render_frames
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise, sfu_pair


def bf16_weights(tensor, dtype=None, dequant_dtype=None):
    import gguf
    from gguf_nodes.dequant import dequantize_tensor

    if (
        getattr(tensor, "tensor_type", None) == gguf.GGMLQuantizationType.BF16
        and dtype == torch.bfloat16
        and dequant_dtype is None
        and not getattr(tensor, "patches", None)
        and len(tensor.tensor_shape) >= 2
    ):
        # The packed GGUF words already contain the BF16 bit patterns.
        return torch.Tensor(tensor.data).view(dtype).reshape(tensor.tensor_shape)
    return dequantize_tensor(tensor, dtype, dequant_dtype)


def cpu_weights(tensor, dtype=None, dequant_dtype=None):
    from gguf_nodes.dequant import dequantize_tensor, is_quantized

    if not is_quantized(tensor):
        return dequantize_tensor(tensor, dtype, dequant_dtype)
    # Decode one packed matrix at a time so the full model stays quantized.
    weights = dequantize_tensor(tensor.to("cpu"), dtype, dequant_dtype)
    return weights.to(tensor.device)


def sampler_noise(x, seed=None):
    stream = PhiloxNoise(seed, pair=sfu_pair)

    def draw(sigma, sigma_next):
        return stream.like(x)

    return draw


def decode(samples, vae):
    import nodes

    # The VAE and LCM start independent streams at the request seed.
    stream = PhiloxNoise(torch.initial_seed(), pair=sfu_pair)
    with patch.object(torch, "randn_like", stream.like):
        return nodes.VAEDecode().decode(samples=samples, vae=vae)


def save_webp(images, options, directory, output):
    from comfy_api.latest import UI

    UI.ImageSaveHelper.get_save_animated_webp_ui(
        images=images,
        filename_prefix=options["filename_prefix"],
        cls=None,
        fps=options["fps"],
        lossless=options["lossless"],
        quality=options["quality"],
        method=4,
    )
    (animation,) = directory.glob("*.webp")
    encode_webp([animation], output, fps=options["fps"])
    animation.unlink()


def load_workflow(work, name):
    source = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((source / "config.json").read_text())
    graph = json.loads((source / "workflow.json").read_text())
    prepare_workspace(work, config["models"])
    config["server_args"].extend(["--disable-dynamic-vram", "--disable-pinned-memory"])
    lookup = configure_nodes(work, config)
    import folder_paths
    from comfy_extras import nodes_lt

    def resolve(node):
        if hasattr(nodes_lt, node):
            return getattr(nodes_lt, node)
        return lookup(node)

    folder_paths.set_output_directory(str(work / "output"))
    return graph, resolve


def input_image(work, row, index):
    image = work / "input" / f"input-{index:03d}.png"
    with Image.open(row["image"]) as source:
        source.convert("RGB").save(image)
    return image.name


@torch.inference_mode()
def run(name, *, image_node, dequantize=bf16_weights):
    requests = image_requests(__doc__)
    torch.npu.set_device(0)
    with TemporaryDirectory() as directory, cpu_generator():
        work = Path(directory)
        graph, resolve = load_workflow(work, name)
        import comfy.k_diffusion.sampling as sampling
        from gguf_nodes import ops
        from gguf_nodes.nodes import UnetLoaderGGUF

        handlers = {"UnetLoaderGGUF": UnetLoaderGGUF().load_unet, "VAEDecode": decode}
        models = {}
        use_lcm = any(
            node["class_type"] == "KSamplerSelect"
            and node["inputs"]["sampler_name"] == "lcm"
            for node in graph.values()
        )
        noise = (
            patch.object(sampling, "default_noise_sampler", sampler_noise)
            if use_lcm
            else nullcontext()
        )
        with patch.object(ops, "dequantize_tensor", dequantize), noise:
            for index, row in enumerate(requests):
                graph[image_node]["inputs"]["image"] = input_image(work, row, index)
                graph["6"]["inputs"]["text"] = row["prompt"]
                graph["72"]["inputs"]["noise_seed"] = row["seed"]
                options = graph["41"]["inputs"]
                options["filename_prefix"] = f"video-{index:03d}"
                frames = render_frames(
                    graph, resolve, models, save_node="41", handlers=handlers
                )
                output = Path(row["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                save_webp(frames, options, work / "output", output)
