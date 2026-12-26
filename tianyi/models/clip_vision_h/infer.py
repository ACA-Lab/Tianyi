"""Extract projected CLIP ViT-H/14 image embeddings from the FP16 vision checkpoint."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch.nn.functional import normalize
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

from tianyi.models.image_features import run_cli


def pixels(path):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        values = np.asarray(image, dtype=np.float32) / 255
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    return torch.from_numpy(((values - mean) / std).transpose(2, 0, 1))


@torch.inference_mode()
def encode(paths, *, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    vision = CLIPVisionConfig(
        hidden_size=1280,
        intermediate_size=5120,
        num_hidden_layers=32,
        num_attention_heads=16,
        image_size=224,
        patch_size=14,
        projection_dim=1024,
    )
    model = CLIPVisionModelWithProjection(vision).half()
    state = load_file(hf_hub_download(**config["weights"]))
    # Transformers regenerates this positional index as a non-persistent buffer.
    positions = state.pop("vision_model.embeddings.position_ids")
    if not torch.equal(positions, torch.arange(257).reshape(1, -1)):
        raise ValueError("Unexpected CLIP position IDs")
    model.load_state_dict(state)
    model.eval().to(device)
    inputs = torch.stack([pixels(path) for path in paths]).half().to(device)
    return (
        normalize(model(pixel_values=inputs).image_embeds.float(), dim=-1).cpu().numpy()
    )


if __name__ == "__main__":
    run_cli(encode, __doc__)
