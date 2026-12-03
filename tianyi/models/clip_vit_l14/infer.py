"""Score an image against candidate texts with CLIP ViT-L/14."""

from pathlib import Path

import torch

from tianyi.models.image_text_similarity import clip_logits, run_cli


def similarity(images, texts):
    return clip_logits(
        Path(__file__).with_name("config.json"), torch.float32, images, texts
    )


if __name__ == "__main__":
    run_cli(similarity, __doc__)
