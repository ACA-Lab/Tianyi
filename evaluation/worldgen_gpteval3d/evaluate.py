"""Score the WorldGen panorama for GPT-Eval3D's snow-covered cabin prompt."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from evaluation.gpteval3d.evaluate import load_prompts
from tianyi.models.worldgen_panorama.infer import format_prompt


def score(image_path, prompt, checkpoint, device="cuda"):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    model = (
        CLIPModel.from_pretrained(**checkpoint, use_safetensors=True).eval().to(device)
    )
    processor = CLIPProcessor.from_pretrained(**checkpoint, use_fast=False)
    with Image.open(image_path) as image, torch.inference_mode():
        inputs = processor(
            text=[prompt],
            images=image.convert("RGB"),
            return_tensors="pt",
            padding=True,
        ).to(device)
        features = model(**inputs)
        return torch.nn.functional.cosine_similarity(
            features.image_embeds, features.text_embeds
        ).item()


def main(*, inference="tianyi.models.worldgen_panorama.infer", device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/worldgen_panorama")
    )
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--device", choices=(device, "cpu"), default=device)
    args = parser.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    index = protocol["prompt_index"]
    prompt = load_prompts()[index]
    image_path = args.output_dir / "generated.png"
    if not args.score_only:
        subprocess.run(
            [
                sys.executable,
                "-m",
                inference,
                "--prompt",
                prompt,
                "--seed",
                str(protocol["seed"]),
                "--output",
                image_path,
            ],
            check=True,
        )
    effective_prompt = format_prompt(prompt)
    value = score(image_path, effective_prompt, protocol["clip"], args.device)
    metrics = {
        "metric": "CLIP ViT-L/14 cosine image-text alignment",
        "value": value,
        "prompt_index": index,
        "subset_position": protocol["subset_position"],
        "prompt": effective_prompt,
        "seed": protocol["seed"],
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
