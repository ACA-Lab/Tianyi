"""Run the BF16 SD3.5 Large TensorRT checkpoint graphs on MLU590."""

from contextlib import contextmanager
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from onnx2torch import convert
from PIL import Image
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5TokenizerFast

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd35_large_tensorrt.onnx_compat import (
    register_compatibility,
)

DEVICE = torch.device("mlu:0")
CONFIG = Path(__file__).resolve().parents[3] / "models/sd35_large_tensorrt/config.json"


def load_denoiser(path):
    model = convert(str(path)).eval()
    for name, layer in model.named_modules():
        if not isinstance(layer, torch.nn.LayerNorm) or 0 not in layer.normalized_shape:
            continue
        shape = tuple(layer.weight.shape)
        if len(shape) != len(layer.normalized_shape) or any(
            old not in (0, new) for old, new in zip(layer.normalized_shape, shape)
        ):
            raise ValueError(f"Ambiguous LayerNorm weight shape at {name}")
        layer.normalized_shape = shape
    return model


@contextmanager
def on_device(model):
    model.to(DEVICE)
    try:
        yield
    finally:
        model.to("cpu")
        torch.mlu.empty_cache()


def load_pipeline(config):
    torch.mlu.set_device(DEVICE)
    register_compatibility()
    base = Path(snapshot_download(**config["framework"]))
    onnx = config["onnx"]
    patterns = [
        pattern
        for pattern in onnx["allow_patterns"]
        if not pattern.startswith(("ONNX/clip_l/", "ONNX/clip_g/"))
    ]
    graphs = (
        Path(
            snapshot_download(
                repo_id=onnx["repo_id"],
                revision=onnx["revision"],
                allow_patterns=patterns,
            )
        )
        / "ONNX"
    )

    tokens = tuple(
        tokenizer.from_pretrained(base / name)
        for tokenizer, name in (
            (CLIPTokenizer, "tokenizer"),
            (CLIPTokenizer, "tokenizer_2"),
            (T5TokenizerFast, "tokenizer_3"),
        )
    )
    clips = tuple(
        CLIPTextModelWithProjection.from_pretrained(
            base / name,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .to(DEVICE)
        for name in ("text_encoder", "text_encoder_2")
    )
    encoders = (*clips, convert(str(graphs / "t5/model_optimized.onnx")).eval())
    denoiser = load_denoiser(graphs / "transformer/bf16/model_optimized.onnx")
    vae = convert(str(graphs / "vae/model_optimized.onnx")).eval()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base / "scheduler")
    return encoders, tokens, denoiser, vae, scheduler


def clip_embeddings(model, tokenizer, text):
    ids = tokenizer(
        [text],
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device=DEVICE, dtype=torch.int32)
    # The original two Torch CLIP fallbacks pass input IDs without a padding mask.
    output = model(ids, output_hidden_states=True)
    return output.hidden_states[-2], output.text_embeds


def encode_prompt(text, encoders, tokens):
    clip_l, clip_g, t5 = encoders
    token_l, token_g, token_t5 = tokens
    left, left_pooled = clip_embeddings(clip_l, token_l, text)
    right, right_pooled = clip_embeddings(clip_g, token_g, text)
    ids = token_t5(
        [text],
        padding="max_length",
        max_length=256,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    ).input_ids.to(device=DEVICE, dtype=torch.int32)
    clip_hidden = torch.nn.functional.pad(torch.cat((left, right), dim=-1), (0, 2048))
    return torch.cat((clip_hidden, t5(ids)), dim=1), torch.cat(
        (left_pooled, right_pooled), dim=-1
    )


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    height,
    width,
    num_inference_steps,
    guidance_scale,
    negative_prompt,
):
    encoders, tokens, denoiser, vae, scheduler = pipe
    with on_device(encoders[-1]):
        negative, negative_pooled = encode_prompt(negative_prompt, encoders, tokens)
        positive, positive_pooled = encode_prompt(prompt, encoders, tokens)
    hidden = torch.cat((negative, positive))
    pooled = torch.cat((negative_pooled, positive_pooled))
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    latents = torch.randn(
        (1, 16, height // 8, width // 8),
        dtype=torch.bfloat16,
        device=DEVICE,
        generator=generator,
    )
    scheduler.set_timesteps(num_inference_steps, device=DEVICE)
    with on_device(denoiser):
        # The exported graph has 19 optional residual inputs packed into one tensor.
        control = torch.zeros(
            (19, 2, height * width // 256, 2432), dtype=torch.bfloat16, device=DEVICE
        )
        for timestep in scheduler.timesteps:
            output = denoiser(
                torch.cat((latents, latents)),
                hidden,
                pooled,
                timestep.float().expand(2),
                control,
            )
            uncond, cond = output.chunk(2)
            guided = uncond + guidance_scale * (cond - uncond)
            latents = scheduler.step(guided, timestep, latents, return_dict=False)[0]
        del control
    with on_device(vae):
        images = vae((latents / 1.5305 + 0.0609).to(torch.bfloat16))
        pixels = ((images[0] + 1) * 255 / 2).clamp(0, 255).permute(1, 2, 0).round()
        return Image.fromarray(pixels.to(torch.uint8).cpu().numpy())


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
    )
