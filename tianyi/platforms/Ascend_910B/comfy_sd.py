"""Run a ComfyUI text-to-image workflow on one Ascend 910B."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from tianyi.models.comfy_video import prepare_workspace, text_requests
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


@contextmanager
def cpu_sampling():
    import comfy.model_management as mm

    supports_fp64 = mm.supports_fp64

    def supports_double(device=None):
        if device is not None and torch.device(device).type == "npu":
            return False
        return supports_fp64(device)

    with cpu_generator(), patch.object(mm, "supports_fp64", supports_double):
        yield


@torch.inference_mode()
def render(graph, requests):
    import nodes

    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(
        **graph["1"]["inputs"]
    )
    sample_images(
        requests,
        model,
        clip,
        vae,
        negative_prompt=graph["3"]["inputs"]["text"],
        latent=graph["4"]["inputs"],
        sampler=graph["5"]["inputs"],
    )


def sample_images(
    requests, model, clip, vae, *, negative_prompt, latent, sampler, make_latent=None
):
    import nodes

    encoder = nodes.CLIPTextEncode()
    negative = encoder.encode(clip, negative_prompt)[0]
    if make_latent is None:
        make_latent = nodes.EmptyLatentImage().generate
    latent = make_latent(**latent)[0]
    options = {
        key: value
        for key, value in sampler.items()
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
        save_image(vae, samples, request["output"])


def save_image(vae, samples, output):
    import nodes

    pixels = nodes.VAEDecode().decode(vae, samples)[0][0].float().cpu().numpy()
    image = Image.fromarray(np.clip(255 * pixels, 0, 255).astype(np.uint8))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, compress_level=4)


def main(name, renderer=render, *, extra_args=(), fp32=True):
    requests = text_requests(__doc__)
    if fp32:
        use_fp32()
    else:
        torch.npu.set_device(0)
    torch.set_num_threads(4)
    model = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((model / "config.json").read_text())
    if prefix := config.get("prompt_prefix"):
        for request in requests:
            request["prompt"] = prefix + request["prompt"]
    graph = json.loads((model / "workflow.json").read_text())
    with TemporaryDirectory() as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        sys.argv[1:] = ["--disable-api-nodes", *extra_args, *config["server_args"]]
        import comfy.options

        comfy.options.enable_args_parsing()
        import folder_paths
        import nodes  # noqa: F401

        for folder in (work / "models").iterdir():
            folder_paths.add_model_folder_path(
                folder.name, str(folder), is_default=True
            )
        renderer(graph, requests)
