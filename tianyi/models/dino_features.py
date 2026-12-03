"""Load a DINO vision transformer and extract its final CLS token."""

import torch
from transformers import AutoImageProcessor, AutoModel


def load(directory, device):
    processor = AutoImageProcessor.from_pretrained(directory)
    model = (
        AutoModel.from_pretrained(directory, torch_dtype=torch.float32)
        .to(device)
        .eval()
    )
    return processor, model


@torch.inference_mode()
def cls_tokens(processor, model, images):
    inputs = processor(images=images, return_tensors="pt").to(model.device)
    return model(**inputs).last_hidden_state[:, 0, :].float()
