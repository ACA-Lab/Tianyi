"""Measure paired cosine similarity and distribution distances in CLIP feature space."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPVisionModelWithProjection

MODEL_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "tianyi/models/sd_image_variations/config.json"
)


def frechet_distance(reference, generated):
    first, second = np.cov(reference, rowvar=False), np.cov(generated, rowvar=False)
    values, vectors = np.linalg.eigh(first)
    root = (vectors * np.sqrt(values.clip(0))) @ vectors.T
    product = root @ second @ root
    trace_root = np.sqrt(np.linalg.eigvalsh((product + product.T) / 2).clip(0)).sum()
    delta = reference.mean(axis=0) - generated.mean(axis=0)
    return float(delta @ delta + np.trace(first) + np.trace(second) - 2 * trace_root)


def kernel_distance(reference, generated):
    count, dimensions = reference.shape
    aa = (reference @ reference.T / dimensions + 1) ** 3
    bb = (generated @ generated.T / dimensions + 1) ** 3
    ab = (reference @ generated.T / dimensions + 1) ** 3
    within = aa.sum() + bb.sum() - np.trace(aa) - np.trace(bb)
    return float(within / (count * (count - 1)) - 2 * ab.mean())


def summarize(reference, generated, bootstrap_seed=1058):
    reference = reference / np.linalg.norm(reference, axis=1, keepdims=True).clip(1e-12)
    generated = generated / np.linalg.norm(generated, axis=1, keepdims=True).clip(1e-12)
    paired = (reference * generated).sum(axis=1)
    rng = np.random.default_rng(bootstrap_seed)
    bootstrap = paired[rng.integers(0, len(paired), (2000, len(paired)))].mean(axis=1)
    return {
        "sample_count": len(paired),
        "mean_paired_clip_cosine": float(paired.mean()),
        "median_paired_clip_cosine": float(np.median(paired)),
        "std_paired_clip_cosine": float(paired.std(ddof=1)),
        "bootstrap_95pct_ci": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
        "clip_fid": frechet_distance(reference, generated),
        "clip_kid": kernel_distance(reference, generated),
        "paired_cosine": paired.tolist(),
    }


@torch.inference_mode()
def embedding(encoder, path, device):
    from tianyi.models.sd_image_variations.infer import PREPROCESS

    with Image.open(path) as image:
        tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    return (
        encoder(tensor.to(device, dtype=torch.float16))
        .image_embeds[0]
        .double()
        .cpu()
        .numpy()
    )


def score(output, *, device="cuda:0"):
    config = json.loads(MODEL_CONFIG.read_text())["checkpoint"]
    model = snapshot_download(**config, allow_patterns=["image_encoder/*"])
    encoder = (
        CLIPVisionModelWithProjection.from_pretrained(
            model,
            subfolder="image_encoder",
            torch_dtype=torch.float16,
            local_files_only=True,
            use_safetensors=False,
        )
        .to(device)
        .eval()
    )
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    reference = np.stack([embedding(encoder, row["image"], device) for row in requests])
    generated = np.stack(
        [embedding(encoder, row["output"], device) for row in requests]
    )
    (output / "metrics.json").write_text(
        json.dumps(summarize(reference, generated), indent=2) + "\n"
    )


if __name__ == "__main__":
    score(Path("/outputs"))
