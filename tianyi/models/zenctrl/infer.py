import argparse
import json
from pathlib import Path

import torch
from diffusers import FluxPipeline
from flux.condition import Condition
from flux.generate import generate
from flux.lora_controller import set_lora_scale
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.modelscope_files import download_files

REPO_ID = "fotographerai/zenctrl_tools"
REVISION = "0632e15f38115bd510645dc0fb0dd8b9d5c6fb7c"
ADAPTER = "weights/zen2con_1440_17000/pytorch_lora_weights.safetensors"
CONFIG = {
    "union_cond_attn": True,
    "add_cond_attn": False,
    "latent_lora": False,
    "independent_condition": False,
}


def load_pipeline(device="cuda:0"):
    source = json.loads(
        Path(__file__).with_name("base.json").read_text(encoding="utf-8")
    )
    base = download_files(**source)
    adapter = Path(hf_hub_download(REPO_ID, ADAPTER, revision=REVISION))
    pipeline = FluxPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    pipeline.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="subject"
    )
    pipeline.set_adapters(["subject"])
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
    getattr(torch, pipeline.device.type).manual_seed_all(seed)
    with set_lora_scale(["subject"], scale=3.0):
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


def main(*, device="cuda:0", generate_image=infer):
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

    pipeline = load_pipeline(device)
    for request in requests:
        generate_image(pipeline, **request)


if __name__ == "__main__":
    main()
