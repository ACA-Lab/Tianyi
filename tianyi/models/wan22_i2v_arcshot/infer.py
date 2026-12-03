"""Generate Wan2.2 I2V clips using the high-noise rank-16 Arcshot adapter."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import nodes
import numpy as np
import torch
from comfy_extras.nodes_model_advanced import ModelSamplingSD3
from comfy_extras.nodes_wan import WanImageToVideo
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.models.video_diffusion import read_requests


class ConditionVAE(comfy.sd.VAE):
    def encode(self, pixels):
        return self.encode_tiled(pixels, tile_x=256, tile_y=256, overlap=64)


def load_expert(root):
    state = {}
    for file in sorted(root.glob("*.safetensors")):
        state.update(comfy.utils.load_torch_file(str(file), safe_load=True))
    return comfy.sd.load_diffusion_model_state_dict(
        state, model_options={"dtype": torch.bfloat16}
    )


def load_models(config):
    root = Path(snapshot_download(**config["checkpoint"]))
    common = Path(snapshot_download(**config["components"])) / "split_files"
    clip = comfy.sd.load_clip(
        ckpt_paths=[str(common / "text_encoders/umt5_xxl_fp16.safetensors")],
        clip_type=comfy.sd.CLIPType.WAN,
    )
    vae = ConditionVAE(
        sd=comfy.utils.load_torch_file(
            str(common / "vae/wan_2.1_vae.safetensors"), safe_load=True
        )
    )
    adapter = comfy.utils.load_torch_file(
        hf_hub_download(**config["adapter"]), safe_load=True
    )
    high = load_expert(root / "high_noise_model")
    low = load_expert(root / "low_noise_model")
    settings = config["sampling"]
    high, _ = comfy.sd.load_lora_for_models(
        high, None, adapter, settings["lora_strength"], 0.0
    )
    shift = ModelSamplingSD3()
    return (
        shift.patch(high, settings["shift"])[0],
        shift.patch(low, settings["shift"])[0],
        clip,
        vae,
    )


@torch.inference_mode()
def generate(high, low, clip, vae, request, settings):
    with Image.open(request["image"]) as source:
        image = torch.from_numpy(np.array(source.convert("RGB"))).float()[None] / 255
    positive = clip.encode_from_tokens_scheduled(clip.tokenize(request["prompt"]))
    negative = clip.encode_from_tokens_scheduled(
        clip.tokenize(settings["negative_prompt"])
    )
    positive, negative, latent = WanImageToVideo.execute(
        positive,
        negative,
        vae,
        settings["width"],
        settings["height"],
        settings["num_frames"],
        1,
        start_image=image,
    ).result
    args = (
        request["seed"],
        settings["num_inference_steps"],
        settings["guidance_scale"],
        "euler",
        "simple",
        positive,
        negative,
    )
    sampler = nodes.KSamplerAdvanced()
    split = settings["high_low_split"]
    latent = sampler.sample(high, "enable", *args, latent, 0, split, "enable")[0]
    latent = sampler.sample(
        low, "disable", *args, latent, split, settings["num_inference_steps"], "disable"
    )[0]
    mm.unload_all_models()
    mm.soft_empty_cache()
    return nodes.VAEDecode().decode(vae, latent)[0]


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    torch.set_num_threads(8)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    high, low, clip, vae = load_models(config)
    for request in requests:
        frames = generate(high, low, clip, vae, request, config["sampling"])
        images = [
            Image.fromarray(
                np.rint(frame.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
            )
            for frame in frames
        ]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as temp:
            webp = Path(temp) / "clip.webp"
            images[0].save(
                webp,
                save_all=True,
                append_images=images[1:],
                duration=1000 / config["fps"],
                loop=0,
                lossless=True,
            )
            encode_webp_h264([webp], output, fps=config["fps"], faststart=True)
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()
