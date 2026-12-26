"""Reconstruct the 100 frozen ImageNet validation inputs."""

import json
import random
from pathlib import Path

import numpy as np
import torch

from evaluation.imagenet_reference import prepare_references
from tianyi.models.vavae_imagenet256.infer import load_model, reconstruct


def main(loader=load_model, accelerator=torch.cuda):
    output = Path("/outputs")
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    inputs = prepare_references(output / "references", manifest)
    reconstructed = output / "reconstructions"
    reconstructed.mkdir(exist_ok=True)
    model = loader()
    for position, source in enumerate(inputs):
        seed = 42 + position
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        accelerator.manual_seed_all(seed)
        reconstruct(model, source).save(reconstructed / f"{source.stem}.png")


if __name__ == "__main__":
    main()
