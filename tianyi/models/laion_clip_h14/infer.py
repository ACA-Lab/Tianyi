"""Score an image against candidate texts with LAION CLIP ViT-H/14 in FP32."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import CLIPConfig, CLIPModel, CLIPProcessor

from tianyi.models.image_text_similarity import checkpoint, logits, run_cli


def similarity(paths, texts, *, device="cuda"):
    torch.manual_seed(42)
    torch.set_num_threads(8)
    directory = Path(checkpoint(Path(__file__).with_name("config.json")))
    model = CLIPModel(CLIPConfig.from_pretrained(directory))
    state = load_file(str(directory / "model.safetensors"))
    # Position IDs are non-persistent buffers in Transformers 4.51.
    for key in (
        "text_model.embeddings.position_ids",
        "vision_model.embeddings.position_ids",
    ):
        model.get_buffer(key).copy_(state.pop(key))
    model.load_state_dict(state)
    del state
    processor = CLIPProcessor.from_pretrained(directory)
    return logits(
        model.eval().to(device),
        processor,
        paths,
        texts,
        16,
        {"padding": True, "truncation": True},
        device=device,
    )


if __name__ == "__main__":
    run_cli(similarity, __doc__)
