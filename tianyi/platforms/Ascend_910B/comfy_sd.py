"""Run the SD 2.1 ComfyUI graph on one Ascend 910B."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.platforms.Ascend_910B.device import use_fp32


@torch.inference_mode()
def render(graph, requests, checkpoints):
    import comfy.options

    comfy.options.enable_args_parsing()
    import folder_paths
    import nodes

    folder_paths.add_model_folder_path("checkpoints", str(checkpoints), is_default=True)
    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(
        **graph["1"]["inputs"]
    )
    encoder = nodes.CLIPTextEncode()
    negative = encoder.encode(clip, graph["3"]["inputs"]["text"])[0]
    latent = nodes.EmptyLatentImage().generate(**graph["4"]["inputs"])[0]
    options = {
        key: value
        for key, value in graph["5"]["inputs"].items()
        if key not in {"model", "positive", "negative", "latent_image", "seed"}
    }
    for request in requests:
        positive = encoder.encode(clip, request["prompt"])[0]
        samples = nodes.KSampler().sample(
            model=model,
            positive=positive,
            negative=negative,
            latent_image=latent,
            seed=request["seed"],
            **options,
        )[0]
        pixels = nodes.VAEDecode().decode(vae, samples)[0][0].cpu().numpy()
        image = Image.fromarray(np.clip(255 * pixels, 0, 255).astype(np.uint8))
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output, compress_level=4)


def main(name):
    requests = text_requests(__doc__)
    use_fp32()
    torch.set_num_threads(4)
    model = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    with TemporaryDirectory() as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        sys.argv[1:] = ["--disable-api-nodes", *config["server_args"]]
        render(graph, requests, work / "models/checkpoints")
