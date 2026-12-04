"""Edit an image with Qwen-Image-Edit-2509 and the dx8152 DiffSynth ControlNet."""

from pathlib import Path

import comfy.lora
import comfy.sd
import folder_paths
import nodes
import numpy as np
import torch
from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
from comfy_extras.nodes_model_patch import (
    ModelPatchLoader,
    QwenImageDiffsynthControlnet,
)
from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file

from tianyi.models.comfy_qwen_image import load_shards, load_text_encoder, load_vae
from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    base = Path(snapshot_download(**config["base"]))
    model = comfy.sd.load_diffusion_model_state_dict(
        load_shards(
            base / "transformer", "diffusion_pytorch_model.safetensors.index.json"
        ),
        model_options={"dtype": torch.bfloat16},
        disable_dynamic=True,
    )
    clip = load_text_encoder(base / "text_encoder")
    vae = load_vae(base / "vae")
    patch_path = Path(hf_hub_download(**config["controlnet"]))
    folder_paths.add_model_folder_path("model_patches", str(patch_path.parent))
    patch = ModelPatchLoader().load_model_patch(patch_path.name)[0]

    lightning = load_file(hf_hub_download(**config["lightning"]))
    keys = comfy.lora.model_lora_keys_unet(model.model, {})
    patched = model.clone()
    patched.add_patches(comfy.lora.load_lora(lightning, keys), 1.0)
    return patched, clip, vae, patch


@torch.inference_mode()
def edit(components, request, sampling):
    model, clip, vae, patch = components
    with Image.open(request["image"]) as source:
        pixels = np.asarray(source.convert("RGB")).copy()
    image = torch.from_numpy(pixels).float().unsqueeze(0) / 255
    mask = torch.ones_like(image[..., 0])
    positive = TextEncodeQwenImageEditPlus.execute(
        clip, request["prompt"], vae, image1=image
    )[0]
    negative = TextEncodeQwenImageEditPlus.execute(clip, "", vae, image1=image)[0]
    latent = nodes.VAEEncode().encode(vae, image)[0]
    model = QwenImageDiffsynthControlnet().diffsynth_controlnet(
        model, patch, vae, image=image, strength=sampling["control_strength"], mask=mask
    )[0]
    model = ModelSamplingAuraFlow().patch_aura(model, sampling["sampling_shift"])[0]
    sampled = nodes.common_ksampler(
        model,
        request["seed"],
        sampling["num_inference_steps"],
        sampling["guidance_scale"],
        sampling["sampler_name"],
        sampling["scheduler"],
        positive,
        negative,
        latent,
        denoise=sampling["denoise"],
    )[0]
    decoded = nodes.VAEDecode().decode(vae, sampled)[0][0]
    if not torch.isfinite(decoded).all():
        raise ValueError("The VAE returned non-finite pixels")
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    pixels = (decoded.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    Image.fromarray(pixels).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
