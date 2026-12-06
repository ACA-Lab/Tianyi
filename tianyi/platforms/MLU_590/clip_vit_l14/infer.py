"""Score image-text pairs with CLIP ViT-L/14 on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.image_text_similarity import clip_logits, run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/clip_vit_l14/config.json"


def similarity(images, texts):
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return clip_logits(CONFIG, torch.float32, images, texts, device="mlu:0")


if __name__ == "__main__":
    run_cli(similarity, __doc__)
