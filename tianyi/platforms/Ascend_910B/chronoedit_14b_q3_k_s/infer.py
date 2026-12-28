"""Generate a five-frame transition with ChronoEdit on Ascend 910B."""

import json
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image
from torch.linalg import solve

from tianyi.models.chronoedit_14b_q3_k_s.infer import encode_clip
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B import comfy_quantization
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import lookup, start_image, wan_workspace


def solve_unipc(matrix, rhs, **kwargs):
    # UniPC solves systems of at most three equations on each correction step.
    if matrix.device.type == "npu":
        return solve(matrix.cpu(), rhs.cpu(), **kwargs).to(matrix.device)
    return solve(matrix, rhs, **kwargs)


def load_transformer(inputs):
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3
    from comfy_extras.nodes_rope import ScaleROPE
    from gguf_nodes.dequant import dequantize_tensor, is_quantized
    from gguf_nodes.nodes import UnetLoaderGGUF

    model = UnetLoaderGGUF().load_unet(**inputs["1"])[0]
    # Expand the frozen Q3_K weights on CPU once, before the first NPU transfer.
    for layer in model.model.modules():
        for name, weight in layer.named_parameters(recurse=False):
            if is_quantized(weight):
                value = dequantize_tensor(weight.cpu()).as_subclass(torch.Tensor)
                setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
    model.size = 0
    model = ModelSamplingSD3().patch(model, inputs["2"]["shift"])[0]
    return ScaleROPE.execute(**dict(inputs["3"], model=model))


def save_clip(frames, directory, target):
    paths = []
    for index, frame in enumerate(frames.cpu()):
        path = directory / f"{index}.png"
        Image.fromarray(np.clip(255.0 * frame.numpy(), 0, 255).astype(np.uint8)).save(
            path
        )
        paths.append(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encode_clip(paths, target, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())


@torch.inference_mode()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    root = Path(__file__).resolve().parents[3] / "models/chronoedit_14b_q3_k_s"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    inputs = {key: node["inputs"] for key, node in graph.items()}
    with (
        wan_workspace(config) as (work, nodes),
        patch.object(torch.linalg, "solve", solve_unipc),
    ):
        comfy_quantization.install()
        model = load_transformer(inputs)
        clip = nodes.CLIPLoader().load_clip(**inputs["4"])
        models = {
            "3": model,
            "4": clip,
            "5": nodes.VAELoader().load_vae(**inputs["5"]),
            "6": nodes.CLIPVisionLoader().load_clip(**inputs["6"]),
            "10": nodes.CLIPTextEncode().encode(clip[0], inputs["10"]["text"]),
        }
        for row in requests:
            start_image(row, graph, models, node="7")
            inputs["9"]["text"] = row["prompt"]
            inputs["12"]["seed"] = row["seed"]
            frames = render_frames(graph, lookup, models, save_node="14")
            save_clip(frames, work / "output", Path(row["output"]))


if __name__ == "__main__":
    main()
