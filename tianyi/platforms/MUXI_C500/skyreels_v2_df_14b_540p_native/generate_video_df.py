"""Run one SkyReels sequence-parallel worker on C500."""

import importlib
import os
import runpy
import sys

import torch


def use_tiled_attention(query_size):
    from xfuser.core.long_ctx_attention.ring import ring_flash_attn

    attention = ring_flash_attn.pytorch_attn_forward

    def tiled(q, k, v, dropout_p, softmax_scale, causal):
        if causal or q.size(1) <= query_size:
            return attention(q, k, v, dropout_p, softmax_scale, causal=causal)

        # Every query attends to the full sequence after the USP exchange.
        outputs, normalizers = [], []
        for chunk in q.split(query_size, dim=1):
            out, lse = attention(
                chunk.contiguous(), k, v, dropout_p, softmax_scale, causal=False
            )
            outputs.append(out)
            normalizers.append(lse)
        return torch.cat(outputs, dim=1), torch.cat(normalizers, dim=-1)

    ring_flash_attn.pytorch_attn_forward = tiled


def run_worker(script, query_size):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # Select the PyTorch kernels in xFuser and SkyReels during import.
    native_flash = sys.modules.get("flash_attn")
    sys.modules["flash_attn"] = None
    sys.modules["flash_attn_interface"] = None
    use_tiled_attention(query_size)
    importlib.import_module("skyreels_v2_infer.modules.attention")

    sys.modules["flash_attn"] = native_flash
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    run_worker("/opt/tianyi/skyreels-df-usp/generate_video_df.py", query_size=2048)
