"""Generate FLUX images with the ComfyUI KSampler workflow."""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_sd import main as run_workflow
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator


def configure_comfy():
    with patch.object(sys, "argv", [sys.argv[0], "--disable-api-nodes"]):
        import comfy.options

        comfy.options.enable_args_parsing()
        import nodes  # noqa: F401


@contextmanager
def sampler_noise():
    import comfy.sample

    def prepare_noise(samples, seed, noise_inds=None):
        torch.manual_seed(seed)
        return cpu_noise(worker, seed, samples.shape, torch.float32).to(samples.dtype)

    with (
        start_generator() as worker,
        patch.object(comfy.sample, "prepare_noise", prepare_noise),
    ):
        yield


def load_gguf(graph, *, folder="diffusion_models", cast_unquantized=False):
    import comfy.sd
    import folder_paths
    import nodes
    from gguf_nodes.dequant import dequantize_tensor, is_quantized
    from gguf_nodes.loader import gguf_sd_loader

    name = graph["1"]["inputs"]["unet_name"]
    path = folder_paths.get_full_path_or_raise(folder, name)
    state, extra = gguf_sd_loader(path)
    # Expand quantized weights on CPU before transferring the model to the NPU.
    for key, tensor in state.items():
        if cast_unquantized or is_quantized(tensor):
            tensor = dequantize_tensor(tensor, dtype=torch.bfloat16)
        state[key] = tensor.as_subclass(torch.Tensor)
    model = comfy.sd.load_diffusion_model_state_dict(
        state,
        model_options={"dtype": torch.bfloat16},
        metadata=extra.get("metadata", {}),
    )
    clip = nodes.DualCLIPLoader().load_clip(**graph["2"]["inputs"])[0]
    vae = nodes.VAELoader().load_vae(**graph["3"]["inputs"])[0]
    return model, clip, vae, nodes.VAEDecode()


@torch.inference_mode()
def render(graph, requests, loader):
    import nodes
    from comfy_extras.nodes_flux import FluxGuidance
    from comfy_extras.nodes_model_advanced import ModelSamplingFlux
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    def inputs(kind):
        return next(
            node["inputs"].copy()
            for node in graph.values()
            if node["class_type"] == kind
        )

    model, clip, vae, decoder = loader(graph)
    shift = inputs("ModelSamplingFlux")
    del shift["model"]
    model = ModelSamplingFlux().patch(model, **shift)[0]
    latent = EmptySD3LatentImage.execute(**inputs("EmptySD3LatentImage"))[0]
    guidance = inputs("FluxGuidance")["guidance"]
    sampler = inputs("KSampler")
    negative = graph[sampler["negative"][0]]
    options = {
        k: v for k, v in sampler.items() if not isinstance(v, list) and k != "seed"
    }
    encoder = nodes.CLIPTextEncode()

    with sampler_noise():
        for request in requests:
            text = encoder.encode(clip, request["prompt"])[0]
            positive = FluxGuidance.execute(text, guidance)[0]
            if negative["class_type"] == "ConditioningZeroOut":
                source = negative["inputs"]["conditioning"]
                conditioning = positive if source == sampler["positive"] else text
                neg = nodes.ConditioningZeroOut().zero_out(conditioning)[0]
            else:
                neg = encoder.encode(clip, negative["inputs"]["text"])[0]
            samples = nodes.KSampler().sample(
                model=model,
                positive=positive,
                negative=neg,
                latent_image=latent,
                seed=request["seed"],
                **options,
            )[0]
            pixels = decoder.decode(vae, samples)[0][0].cpu().numpy()
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8)).save(output)


def main(name, loader=load_gguf):
    run_workflow(name, lambda graph, requests: render(graph, requests, loader))
