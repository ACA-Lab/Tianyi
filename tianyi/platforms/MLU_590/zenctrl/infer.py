import argparse
import json
import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from diffusers import FluxPipeline
from diffusers.models.autoencoders import vae
from diffusers.models.embeddings import get_1d_rotary_pos_embed
from diffusers.models.transformers import transformer_flux
from diffusers.pipelines.flux import pipeline_flux
from flux.condition import Condition
from flux.generate import generate
from flux.lora_controller import set_lora_scale
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.a100_noise import normal_noise

REPO_ID = "fotographerai/zenctrl_tools"
REVISION = "0632e15f38115bd510645dc0fb0dd8b9d5c6fb7c"
ADAPTER = "weights/zen2con_1440_17000/pytorch_lora_weights.safetensors"
CONFIG = {
    "union_cond_attn": True,
    "add_cond_attn": False,
    "latent_lora": False,
    "independent_condition": False,
}


def project(layer, x):
    # Split the reduction only for the 64 × 64 image tokens. Keep BF16 partial sums.
    if x.size(-2) != 4096:
        return F.linear(x, layer.weight)
    parts = [
        F.linear(tokens.contiguous(), weight.contiguous())
        for tokens, weight in zip(
            x.split(640, dim=-1), layer.weight.split(640, dim=-1), strict=True
        )
    ]
    return torch.stack(parts).sum(dim=0, dtype=x.dtype)


def subject_noise(seed):
    # The starting latent and the two subject encodings advance one Philox stream.
    offset = 0

    def draw(shape, *, device, dtype, generator=None):
        nonlocal offset
        noise, offset = normal_noise(seed, math.prod(shape), offset)
        noise += 0.0
        return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)

    return draw


def rotary_embedding(dim, pos, **kwargs):
    # Build FP64 frequencies on the host to avoid narrowing them on MLU.
    if pos.device.type == "mlu" and kwargs.get("freqs_dtype") == torch.float64:
        return tuple(
            x.to(pos.device) for x in get_1d_rotary_pos_embed(dim, pos.cpu(), **kwargs)
        )
    return get_1d_rotary_pos_embed(dim, pos, **kwargs)


def load_pipeline():
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    source = json.loads(
        Path(__file__).with_name("base.json").read_text(encoding="utf-8")
    )
    base = download_files(**source)
    adapter = Path(hf_hub_download(REPO_ID, ADAPTER, revision=REVISION))
    pipeline = FluxPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("mlu:0")
    pipeline.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="subject"
    )
    pipeline.set_adapters(["subject"])
    projections = tuple(f".attn.to_{key}.lora_A.subject" for key in "qkv")
    for name, layer in pipeline.transformer.named_modules():
        if name.endswith(projections):
            layer.forward = partial(project, layer)
    return pipeline


def prepare_subject(path):
    with Image.open(path) as source:
        image = source.convert("RGBA")
    width, height = image.size
    side = min(width, height)
    image = image.crop(
        (
            (width - side) // 2,
            (height - side) // 2,
            (width + side) // 2,
            (height + side) // 2,
        )
    )
    image = image.resize((1024, 1024), Image.Resampling.LANCZOS)
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.paste(image, (0, 0), mask=image)
    return background.convert("RGB")


@torch.inference_mode()
def infer(pipeline, image, prompt, seed, output):
    subject = prepare_subject(image)
    conditions = [
        Condition("subject", subject, position_delta=(0, 64)),
        Condition("subject", subject, position_delta=(0, -64)),
    ]
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    draw = subject_noise(seed)
    with (
        patch.object(vae, "randn_tensor", draw),
        patch.object(pipeline_flux, "randn_tensor", draw),
        patch.object(transformer_flux, "get_1d_rotary_pos_embed", rotary_embedding),
        set_lora_scale(["subject"], scale=3.0),
    ):
        result = generate(
            pipeline,
            prompt=prompt,
            conditions=conditions,
            num_inference_steps=8,
            height=1024,
            width=1024,
            condition_scale=[1.0, 1.0],
            model_config=CONFIG,
            default_lora=True,
        ).images[0]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a scene from a subject reference with ZenCtrl."
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument(
        "--requests",
        type=Path,
        help="JSON list of image, prompt, seed and output fields.",
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = json.loads(args.requests.read_text(encoding="utf-8"))
    else:
        if args.prompt is None or args.output is None:
            parser.error("--image requires --prompt and --output")
        requests = [
            {
                "image": args.image,
                "prompt": args.prompt,
                "seed": args.seed,
                "output": args.output,
            }
        ]

    pipeline = load_pipeline()
    for request in requests:
        infer(pipeline, **request)


if __name__ == "__main__":
    main()
