"""Extract L2-normalized CLS embeddings with DINOv2 Large."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoModel

from tianyi.models.image_features import run_cli


@torch.inference_mode()
def encode(paths, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    directory = snapshot_download(**config["weights"])
    processor = AutoImageProcessor.from_pretrained(directory)
    model = (
        AutoModel.from_pretrained(directory, torch_dtype=torch.float16)
        .eval()
        .to(device)
    )
    features = []
    for start in range(0, len(paths), 8):
        images = []
        for path in paths[start : start + 8]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to(device)
        cls = model(**inputs).last_hidden_state[:, 0, :].float()
        features.append(normalize(cls, dim=-1).cpu().numpy())
    return np.concatenate(features)


if __name__ == "__main__":
    run_cli(encode, __doc__)
