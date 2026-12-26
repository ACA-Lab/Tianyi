"""Generate BF16 images with the SD 3.5 Large TensorRT export on MetaX C500."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5TokenizerFast

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.sd35_large_tensorrt.graph import BF16Graph

CONFIG = Path(__file__).resolve().parents[3] / "models/sd35_large_tensorrt/config.json"


def load_pipeline(config):
    base = Path(snapshot_download(**config["framework"]))
    graphs = (
        Path(
            snapshot_download(
                **config["onnx"], ignore_patterns=["ONNX/clip_l/*", "ONNX/clip_g/*"]
            )
        )
        / "ONNX"
    )
    clips = [
        (
            CLIPTokenizer.from_pretrained(base / tokenizer),
            CLIPTextModelWithProjection.from_pretrained(
                base / encoder, dtype=torch.bfloat16
            ).eval(),
        )
        for tokenizer, encoder in (
            ("tokenizer", "text_encoder"),
            ("tokenizer_2", "text_encoder_2"),
        )
    ]
    return SimpleNamespace(
        clips=clips,
        tokenizer=T5TokenizerFast.from_pretrained(base / "tokenizer_3"),
        t5=BF16Graph(graphs / "t5/model_optimized.onnx"),
        transformer=BF16Graph(graphs / "transformer/bf16/model_optimized.onnx"),
        vae=BF16Graph(graphs / "vae/model_optimized.onnx"),
        model_config=json.loads((base / "transformer/config.json").read_text()),
        vae_config=json.loads((base / "vae/config.json").read_text()),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            base, subfolder="scheduler"
        ),
    )


def tokenize(tokenizer, prompt, length):
    return tokenizer(
        [prompt],
        padding="max_length",
        max_length=length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    ).input_ids.to(device="cuda", dtype=torch.int32)


def encode(pipe, prompt):
    hidden, pooled = [], []
    for tokenizer, clip in pipe.clips:
        ids = tokenize(tokenizer, prompt, tokenizer.model_max_length)
        output = clip(ids, output_hidden_states=True)
        hidden.append(output.hidden_states[-2])
        pooled.append(output.text_embeds)
    text = pipe.t5(input_ids=tokenize(pipe.tokenizer, prompt, 256))["text_embeddings"]
    clip_hidden = torch.cat(hidden, dim=-1)
    padded = F.pad(clip_hidden, (0, text.shape[-1] - clip_hidden.shape[-1]))
    return torch.cat([padded, text], dim=1), torch.cat(pooled, dim=-1)


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    height,
    width,
    negative_prompt,
    num_inference_steps,
    guidance_scale,
):
    generator = torch.Generator("cuda").manual_seed(seed)
    for _, clip in pipe.clips:
        clip.to("cuda")
    with pipe.t5.on_device():
        positive, positive_pool = encode(pipe, prompt)
        negative, negative_pool = encode(pipe, negative_prompt)
    for _, clip in pipe.clips:
        clip.cpu()
    hidden = torch.cat([negative, positive])
    pooled = torch.cat([negative_pool, positive_pool])
    config = pipe.model_config
    latents = torch.randn(
        (1, config["in_channels"], height // 8, width // 8),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    pipe.scheduler.set_timesteps(num_inference_steps, device="cuda")

    # The text-only export still takes 19 empty ControlNet residuals.
    residuals = latents.new_zeros(
        (
            19,
            2,
            (height // 16) * (width // 16),
            config["num_attention_heads"] * config["attention_head_dim"],
        )
    )
    with pipe.transformer.on_device() as denoise:
        for t in pipe.scheduler.timesteps:
            prediction = denoise(
                hidden_states=torch.cat([latents, latents]),
                timestep=t.expand(2),
                encoder_hidden_states=hidden,
                pooled_projections=pooled,
                block_controlnet_hidden_states=residuals,
            )["latent"]
            uncond, cond = prediction.chunk(2)
            noise = uncond + guidance_scale * (cond - uncond)
            latents = pipe.scheduler.step(noise, t, latents, return_dict=False)[0]

    latents = (
        latents / pipe.vae_config["scaling_factor"] + pipe.vae_config["shift_factor"]
    )
    with pipe.vae.on_device() as decode:
        image = decode(latent=latents)["images"][0]
    pixels = ((image + 1) * 255 / 2).clamp(0, 255).permute(1, 2, 0).round().byte()
    return Image.fromarray(pixels.cpu().numpy())


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
