"""Pair class labels with individual CPU noise seeds for PixNerd prediction."""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


def save_png(image, metadata, directory):
    Image.fromarray(image).save(Path(directory) / metadata["filename"])


class ClassSeedDataset(Dataset):
    def __init__(self, manifest_path: str):
        self.rows = json.loads(Path(manifest_path).read_text())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        seed, label = row["seed"], row["label"]
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latent = torch.randn((3, 256, 256), generator=generator, dtype=torch.float32)
        metadata = {
            "filename": f"sample_{index:03d}_seed{seed}_label{label:04d}.png",
            "seed": seed,
            "condition": label,
            "save_fn": save_png,
        }
        return latent, label, metadata
