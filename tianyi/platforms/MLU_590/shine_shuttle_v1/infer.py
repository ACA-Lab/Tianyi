"""Generate 49-frame videos with SHINE SHUTTLE V1 on MLU590."""

from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/shine_shuttle_v1/config.json"


class QueryChunks:
    def __getattr__(self, name):
        return getattr(F, name)

    @staticmethod
    def scaled_dot_product_attention(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
    ):
        attention = F.scaled_dot_product_attention
        if attn_mask is not None or dropout_p or is_causal:
            return attention(query, key, value, attn_mask, dropout_p, is_causal)

        # Keep all keys and values. Limit the FP32 score matrix to 4 GiB per call.
        batch, heads, rows, _ = query.shape
        row_bytes = batch * heads * key.size(-2) * query.element_size()
        limit = 4 * 1024**3 // row_bytes
        if rows <= limit:
            return attention(query, key, value)
        step = limit // 32 * 32 if limit >= 32 else max(1, limit)
        output = torch.empty_like(query)
        for start in range(0, rows, step):
            block = query[..., start : start + step, :]
            output[..., start : start + step, :].copy_(attention(block, key, value))
        return output


if __name__ == "__main__":
    prepare_runtime()
    from diffusers.models import attention_processor
    from diffusers.utils import export_to_video

    from tianyi.models.shine_shuttle_v1.infer import load_pipeline

    attention_processor.F = QueryChunks()
    run_cli(load_pipeline, CONFIG, save_video=export_to_video, offload_device="mlu:0")
