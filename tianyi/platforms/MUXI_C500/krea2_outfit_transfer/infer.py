"""Transfer an outfit from a garment photo to a person on MetaX C500."""

import sys
from pathlib import Path

import peft.tuners.lora.model as lora
import torch
import torch.nn.functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_outfit_transfer import infer


class OutfitAttention:
    def __getattr__(self, name):
        return getattr(F, name)

    def scaled_dot_product_attention(self, query, key, value, **kwargs):
        # Each group keeps the full sequence and 12 query heads per 3 KV heads.
        groups = zip(query.chunk(4, dim=1), key.chunk(4, dim=1), value.chunk(4, dim=1))
        return torch.cat(
            [F.scaled_dot_product_attention(q, k, v, **kwargs) for q, k, v in groups],
            dim=1,
        )


def load_pipeline(config):
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    pipe = infer.load_pipeline(config)
    sys.modules[type(pipe.transformer).__module__].F = OutfitAttention()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
