"""Edit one or more images with the 6chan FLUX.1 Kontext FP8 checkpoint."""

from pathlib import Path

import comfy.sd
import comfy.utils
import folder_paths
import nodes
import numpy as np
import torch
from comfy_extras.nodes_edit_model import ReferenceLatent
from comfy_extras.nodes_flux import FluxGuidance, FluxKontextImageScale
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, *, load_model=comfy.sd.load_diffusion_model):
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = download_files(**config["base"])
    model = load_model(checkpoint, model_options={"dtype": torch.float8_e4m3fn})
    clip_state = comfy.utils.load_torch_file(
        str(base / "text_encoder/model.safetensors"), safe_load=True
    )
    t5 = {}
    for shard in sorted((base / "text_encoder_2").glob("model-*-of-*.safetensors")):
        t5.update(comfy.utils.load_torch_file(str(shard), safe_load=True))
    clip = comfy.sd.load_text_encoder_state_dicts(
        [clip_state, t5],
        clip_type=comfy.sd.CLIPType.FLUX,
        model_options={"dtype": torch.bfloat16},
    )
    vae_state = comfy.utils.load_torch_file(
        str(base / "vae/diffusion_pytorch_model.safetensors"), safe_load=True
    )
    return model, clip, comfy.sd.VAE(sd=vae_state, dtype=torch.bfloat16)


@torch.inference_mode()
def edit(pipeline, request, sampling):
    model, clip, vae = pipeline
    source = Path(request["image"]).resolve()
    folder_paths.set_input_directory(str(source.parent))
    pixels = nodes.LoadImage().load_image(source.name)[0]
    image = FluxKontextImageScale.execute(pixels)[0]
    latent = nodes.VAEEncode().encode(vae, image)[0]
    prompt = nodes.CLIPTextEncode().encode(clip, request["prompt"])[0]
    negative = nodes.ConditioningZeroOut().zero_out(prompt)[0]
    positive = FluxGuidance.execute(
        ReferenceLatent.execute(prompt, latent)[0], sampling["guidance"]
    )[0]
    sampled = nodes.KSampler().sample(
        model,
        request["seed"],
        sampling["steps"],
        sampling["cfg"],
        sampling["sampler_name"],
        sampling["scheduler"],
        positive,
        negative,
        latent,
        denoise=sampling["denoise"],
    )[0]
    output = nodes.VAEDecode().decode(vae, sampled)[0][0]
    result = Image.fromarray((output.cpu().numpy().clip(0, 1) * 255).astype(np.uint8))
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
