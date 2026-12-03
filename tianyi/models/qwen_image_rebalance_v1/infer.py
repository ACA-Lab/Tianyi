"""Generate images with the QwenImage Rebalance V1 transformer and Lightning V2."""

import gc
import json
from pathlib import Path

import comfy.lora
import comfy.model_management
import comfy.sd
import nodes
import numpy as np
import torch
from comfy_extras.nodes_sd3 import EmptySD3LatentImage
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file

from tianyi.models.comfy_video import image_requests


def load_pipeline(config):
    torch.set_num_threads(8)
    model = comfy.sd.load_diffusion_model_state_dict(
        load_file(hf_hub_download(**config["checkpoint"])),
        model_options={"dtype": torch.float8_e4m3fn},
        disable_dynamic=True,
    )
    lora = load_file(hf_hub_download(**config["lightning"]))
    keys = comfy.lora.model_lora_keys_unet(model.model, {})
    patched = model.clone()
    patched.add_patches(comfy.lora.load_lora(lora, keys), 1.0)
    del model, lora

    base = Path(snapshot_download(**config["base"]))
    encoder = base / "text_encoder"
    index = json.loads((encoder / "model.safetensors.index.json").read_text())
    state = {}
    for filename in sorted(set(index["weight_map"].values())):
        state.update(load_file(encoder / filename))
    clip = comfy.sd.load_text_encoder_state_dicts(
        [state],
        clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
        model_options={"dtype": torch.bfloat16},
        disable_dynamic=True,
    )
    del state

    tensors = load_file(base / "vae" / "diffusion_pytorch_model.safetensors")
    names = json.loads(Path(__file__).with_name("vae_keys.json").read_text())
    vae = comfy.sd.VAE(sd={names[key]: tensor for key, tensor in tensors.items()})
    return patched, clip, vae


@torch.inference_mode()
def generate(model, clip, vae, prompt, seed, sampling):
    positive = nodes.CLIPTextEncode().encode(clip, prompt)[0]
    negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
    latent = EmptySD3LatentImage.generate(
        sampling["width"], sampling["height"], sampling["num_images_per_prompt"]
    )[0]
    sampled = nodes.common_ksampler(
        model,
        seed,
        sampling["num_inference_steps"],
        sampling["guidance_scale"],
        sampling["sampler_name"],
        sampling["scheduler"],
        positive,
        negative,
        latent,
        denoise=sampling["denoise"],
    )[0]
    comfy.model_management.unload_all_models()
    gc.collect()
    decoded = nodes.VAEDecode().decode(vae, sampled)[0][0]
    pixels = (decoded.cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    return Image.fromarray(pixels)


def main():
    requests = image_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model, clip, vae = load_pipeline(config)
    for request in requests:
        image = generate(
            model, clip, vae, request["prompt"], request["seed"], config["sampling"]
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
