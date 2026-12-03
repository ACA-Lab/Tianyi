"""Score an RGB image against candidate texts with SigLIP SO400M/14."""

from pathlib import Path

import torch
from transformers import AutoProcessor, SiglipModel

from tianyi.models.image_text_similarity import checkpoint, logits, run_cli


def similarity(paths, texts):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    directory = checkpoint(Path(__file__).with_name("config.json"))
    processor = AutoProcessor.from_pretrained(directory)
    model = (
        SiglipModel.from_pretrained(directory, torch_dtype=torch.float16).eval().cuda()
    )
    return logits(
        model, processor, paths, texts, 8, {"padding": "max_length"}, batch_seed=42
    )


if __name__ == "__main__":
    run_cli(similarity, __doc__)
