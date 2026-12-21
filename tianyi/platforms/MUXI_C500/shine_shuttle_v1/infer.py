"""Generate SHINE SHUTTLE videos with batched FP32 attention on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.shine_shuttle_v1 import infer


def batched_attention(query, key, value, *args, **kwargs):
    if query.ndim == 4 and query.dtype == torch.float32:
        # Keep each batch of FP32 attention scores within 4 GiB.
        scores = query.size(1) * query.size(2) * key.size(2)
        batch = max(1, (1 << 30) // scores)
        if batch < query.size(0):
            chunks = zip(query.split(batch), key.split(batch), value.split(batch))
            return torch.cat(
                [
                    scaled_dot_product_attention(q, k, v, *args, **kwargs)
                    for q, k, v in chunks
                ]
            )
    return scaled_dot_product_attention(query, key, value, *args, **kwargs)


if __name__ == "__main__":
    with patch.object(F, "scaled_dot_product_attention", batched_attention):
        infer.run_cli(
            infer.load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            save_video=infer.export_to_video,
        )
