"""Generate Lumina 2 images with ComfyUI's native CPU noise."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_sd import main as workflow


def load_checkpoint(graph):
    import nodes

    return nodes.CheckpointLoaderSimple().load_checkpoint(**graph["1"]["inputs"])


@torch.inference_mode()
def generate(graph, requests, loader):
    import nodes
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    inputs = {node["class_type"]: node["inputs"] for node in graph.values()}
    model, clip, vae = loader(graph)
    shift = inputs["ModelSamplingAuraFlow"]["shift"]
    model = ModelSamplingAuraFlow().patch_aura(model, shift)[0]
    latent = EmptySD3LatentImage.execute(**inputs["EmptySD3LatentImage"])[0]
    sampler = inputs["KSampler"]
    encode = nodes.CLIPTextEncode().encode
    negative = encode(clip, graph[sampler["negative"][0]]["inputs"]["text"])[0]
    for row in requests:
        positive = encode(clip, row["prompt"])[0]
        options = dict(
            sampler,
            model=model,
            seed=row["seed"],
            positive=positive,
            negative=negative,
            latent_image=latent,
        )
        samples = nodes.KSampler().sample(**options)[0]
        pixels = nodes.VAEDecode().decode(vae, samples)[0][0].cpu().numpy()
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(np.clip(255 * pixels, 0, 255).astype(np.uint8))
        image.save(output, compress_level=4)


def main(name, loader=load_checkpoint):
    workflow(name, lambda graph, requests: generate(graph, requests, loader))
