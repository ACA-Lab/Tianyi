"""Rank videos against captions with CLIP4Clip on MLU590."""

import torch
from transformers.integrations import deepspeed

from tianyi.models.clip4clip import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    # DeepSpeed is optional and probes CUDA during Transformers model loading.
    deepspeed.is_deepspeed_available = lambda: False
    set_precision()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    infer.main(load_model)
