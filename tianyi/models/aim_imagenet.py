"""Sample class-conditioned ImageNet images with the AiM autoregressive model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from models.aim import AiM
from PIL import Image


def main(config_file, *, device="cuda", prepare_label=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = json.loads(config_file.read_text())["checkpoint"]
    model = (
        AiM.from_pretrained(
            snapshot_download(
                **checkpoint, allow_patterns=["config.json", "model.safetensors"]
            )
        )
        .eval()
        .to(device)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (
        torch.inference_mode(),
        (args.output_dir / "samples.jsonl").open("w") as records,
    ):
        for i in range(args.count):
            seed = args.seed + i
            torch.manual_seed(seed)
            label = torch.randint(model.num_classes, (1, 1), device=device)
            if prepare_label is not None:
                prepare_label(seed, label, model.num_classes)
            decoded = model.generate(
                c=label, batch=1, temperature=1.0, top_p=0.98, top_k=600, cfg_scale=5.0
            )
            rgb = decoded[0].permute(1, 2, 0).float().cpu().numpy()
            if rgb.min() < 0:
                rgb = (rgb + 1) / 2
            name = f"{i:03d}.png"
            Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(
                args.output_dir / name
            )
            records.write(
                json.dumps({"seed": seed, "class_id": label.item(), "file": name})
                + "\n"
            )
