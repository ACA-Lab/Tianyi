"""Run the FLUX.2 Klein image workflows directly through ComfyUI nodes."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.cpu_noise import (
    cpu_generator,
    cpu_noise,
    start_generator,
)
from tianyi.platforms.Ascend_910B.device import use_fp32


class RandomNoise:
    def __init__(self, worker, seed):
        self.worker = worker
        self.seed = seed

    def generate_noise(self, latent):
        samples = latent["samples"]
        torch.manual_seed(self.seed)
        noise = cpu_noise(self.worker, self.seed, samples.shape, torch.float32)
        return noise.to(samples.dtype)


def configure_nodes(work, config):
    args = config["server_args"].copy()
    if "--async-offload" in args:
        index = args.index("--async-offload")
        del args[index : index + 2]
    sys.argv[1:] = [
        "--disable-api-nodes",
        "--disable-metadata",
        "--use-pytorch-cross-attention",
        *args,
    ]
    import comfy.options

    comfy.options.enable_args_parsing()
    import folder_paths
    import nodes
    from comfy_extras import (
        nodes_custom_sampler,
        nodes_edit_model,
        nodes_flux,
        nodes_post_processing,
    )

    from tianyi.platforms.Ascend_910B.comfy_quantization import install

    install()
    folder_paths.set_input_directory(str(work / "input"))
    folder_paths.set_temp_directory(str(work / "temp"))
    for folder in (work / "models").iterdir():
        folder_paths.add_model_folder_path(folder.name, str(folder), is_default=True)

    def lookup(name):
        for module in (
            nodes,
            nodes_custom_sampler,
            nodes_edit_model,
            nodes_post_processing,
            nodes_flux,
        ):
            if hasattr(module, name):
                return getattr(module, name)
        return nodes.NODE_CLASS_MAPPINGS[name]

    return lookup


def execute_graph(
    graph,
    lookup,
    models,
    worker=None,
    *,
    save_node="9",
    handlers=None,
    output_field="images",
    cache_keys=(),
):
    cache = {}

    def run(key):
        if key in models:
            return models[key]
        if key in cache:
            return cache[key]
        node = graph[key]
        name = node["class_type"]
        inputs = {
            field: run(value[0])[value[1]] if isinstance(value, list) else value
            for field, value in node["inputs"].items()
        }
        if handlers and name in handlers:
            result = handlers[name](**inputs)
        elif name == "GetImageSize":
            batch, height, width, _ = inputs["image"].shape
            result = (width, height, batch)
        elif name == "RandomNoise" and worker is not None:
            result = (RandomNoise(worker, inputs["noise_seed"]),)
        else:
            cls = lookup(name)
            execute = (
                cls.execute
                if hasattr(cls, "define_schema")
                else getattr(cls(), cls.FUNCTION)
            )
            result = execute(**inputs)
        if key in cache_keys or name in {
            "CheckpointLoaderSimple",
            "CompleteLTX19BDistill",
            "LTX2GGUFWithConnectors",
            "LTXICLoRALoaderModelOnly",
            "LTXAVTextEncoderLoader",
            "LTXVAudioVAELoader",
            "CLIPSetLastLayer",
            "UNETLoader",
            "OTUNetLoaderW8A8",
            "CLIPLoader",
            "DualCLIPLoader",
            "VAELoader",
            "LoaderGGUF",
            "UnetLoaderGGUF",
            "SDNQLoader",
            "ClipLoaderGGUF",
            "VaeGGUF",
            "LoraLoaderModelOnly",
            "CFGNorm",
            "ModelSamplingAuraFlow",
        }:
            models[key] = result
        cache[key] = result
        return result

    def resolve(field):
        output, index = graph[save_node]["inputs"][field]
        return run(output)[index]

    frames = (
        tuple(resolve(field) for field in output_field)
        if isinstance(output_field, tuple)
        else resolve(output_field)
    )
    cache.clear()
    return frames


render_frames = torch.inference_mode()(execute_graph)


@torch.inference_mode()
def render(graph, lookup, models, worker=None, *, save_node="9", handlers=None):
    frames = render_frames(
        graph, lookup, models, worker, save_node=save_node, handlers=handlers
    )
    pixels = frames[0].cpu().numpy()
    return Image.fromarray(np.clip(pixels * 255, 0, 255).astype(np.uint8))


def main(
    name,
    *,
    image_node=(),
    prompt_node,
    prompt_key="text",
    seed_node,
    seed_field="noise_seed",
    save_node="9",
    copy_input=False,
    setup=None,
    work_dir=None,
):
    nodes = (image_node,) if isinstance(image_node, str) else image_node
    if nodes:
        requests = read_requests(
            __doc__, image_count=len(nodes) if len(nodes) > 1 else None
        )
    else:
        requests = text_requests(__doc__)
    use_fp32()
    model = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    models = {}
    # KSampler draws its own noise. RandomNoise accepts a precomputed tensor.
    generator = cpu_generator if seed_field == "seed" else start_generator
    with TemporaryDirectory(dir=work_dir) as directory, generator() as worker:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        lookup = configure_nodes(work, config)
        handlers = setup(work, config, graph) if setup else None
        for request in requests:
            images = [request["image"]] if len(nodes) == 1 else request.get("image", ())
            for key, path in zip(nodes, images, strict=True):
                source = Path(path)
                filename = f"input-{key}"
                if copy_input:
                    filename += source.suffix
                    shutil.copyfile(source, work / "input" / filename)
                else:
                    filename += ".png"
                    with Image.open(source) as image:
                        image.convert("RGB").save(work / "input" / filename)
                graph[key]["inputs"]["image"] = filename
            graph[prompt_node]["inputs"][prompt_key] = request["prompt"]
            graph[seed_node]["inputs"][seed_field] = request["seed"]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            render(
                graph, lookup, models, worker, save_node=save_node, handlers=handlers
            ).save(output, compress_level=4)
