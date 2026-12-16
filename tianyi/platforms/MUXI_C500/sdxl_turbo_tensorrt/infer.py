"""Generate images from the SDXL Turbo TensorRT export on MetaX C500."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTokenizer

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.sdxl_turbo_tensorrt.graph import Graph

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_turbo_tensorrt/config.json"


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    base = Path(snapshot_download(**config["base"]))
    models = Path(snapshot_download(**config["onnx"]))
    encoders = [
        (
            CLIPTokenizer.from_pretrained(base / tokenizer),
            Graph(models / name / "model.onnx", ("hidden_states",)),
        )
        for tokenizer, name in (("tokenizer", "clip.opt"), ("tokenizer_2", "clip2.opt"))
    ]
    unet = Graph(models / "unetxl.opt/model.onnx")
    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        base, subfolder="scheduler"
    )
    vae = AutoencoderKL.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float32
    ).to("cuda")
    return encoders, unet, scheduler, vae


@torch.inference_mode()
def generate(
    runtime,
    prompt,
    *,
    seed,
    width,
    height,
    num_inference_steps,
    guidance_scale,
    negative_prompt,
):
    encoders, unet, scheduler, vae = runtime
    generator = torch.Generator("cuda").manual_seed(seed)
    scheduler.set_timesteps(num_inference_steps, device="cuda")
    latents = torch.randn(
        (1, 4, height // 8, width // 8),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    latents = latents * scheduler.init_noise_sigma

    if guidance_scale != 0 or negative_prompt:
        raise ValueError(
            "The Turbo UNet export takes one conditional sample without guidance."
        )
    embeddings = []
    for tokenizer, encoder in encoders:
        ids = tokenizer(
            [prompt],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        outputs = encoder(input_ids=ids.to("cuda"))
        embeddings.append(outputs["hidden_states"])
    hidden = torch.cat(embeddings, dim=-1)
    time_ids = hidden.new_tensor([[height, width, 0, 0, height, width]])
    for timestep in scheduler.timesteps:
        noise = unet(
            sample=scheduler.scale_model_input(latents, timestep),
            timestep=timestep.float().reshape(1),
            encoder_hidden_states=hidden,
            text_embeds=outputs["text_embeddings"],
            time_ids=time_ids,
        )["latent"]
        latents = scheduler.step(
            noise, timestep, latents, generator=generator, return_dict=False
        )[0]

    image = vae.decode(((1 / vae.config.scaling_factor) * latents).float()).sample[0]
    pixels = ((image + 1) * 127.5).clamp(0, 255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
