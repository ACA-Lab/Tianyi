"""Run the SkyReels-V2 540P Q3_K_S image-to-video workflow on Ascend."""

import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
import torch
import torch_npu

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_klein import execute_graph
from tianyi.platforms.Ascend_910B.comfy_wan import (
    lookup,
    save_animation,
    start_image,
    wan_workspace,
)
from tianyi.platforms.Ascend_910B.skyreels_v2_i2v_540p_q3_k_s.weights import (
    host_weights,
)


def attention(fallback, q, k, v, *args, **kwargs):
    if (
        q.device.type != "npu"
        or q.ndim != 4
        or q.size(2) <= 2048
        or q.size(-1) != 128
        or q.dtype not in (torch.float16, torch.bfloat16)
        or args
        or kwargs.get("is_causal")
        or kwargs.get("dropout_p")
        or kwargs.get("attn_mask") is not None
        or kwargs.get("enable_gqa")
    ):
        return fallback(q, k, v, *args, **kwargs)

    # Only the queries are split. Each query sees the full key and value sequence.
    k, v = k.contiguous(), v.contiguous()
    result = torch.empty_like(q)
    for start in range(0, q.size(2), 4096):
        block = slice(start, start + 4096)
        result[:, :, block] = torch_npu.npu_fusion_attention(
            q[:, :, block].contiguous(),
            k,
            v,
            q.size(1),
            "BNSD",
            scale=kwargs.get("scale") or q.size(-1) ** -0.5,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=2147483647,
            sparse_mode=0,
            inner_precise=0,
        )[0]
    return result


def save_clip(webp, target, fps):
    encode_webp_h264(
        [webp],
        target,
        fps=fps,
        preset="fast",
        faststart=True,
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
    )


@torch.no_grad()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    root = Path(__file__).resolve().parents[3] / "models/skyreels_v2_i2v_540p_q3_k_s"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    with wan_workspace(config, disable_hf32=False) as (work, nodes), host_weights():
        import comfy.ops

        fused = partial(attention, comfy.ops.scaled_dot_product_attention)
        decode = torch.inference_mode()(nodes.VAEDecodeTiled().decode)
        models = {}
        with patch.object(comfy.ops, "scaled_dot_product_attention", fused):
            for row in requests:
                start_image(row, graph, models, node="11")
                graph["4"]["inputs"]["text"] = row["prompt"]
                graph["8"]["inputs"]["seed"] = row["seed"]
                frames = execute_graph(
                    graph,
                    lookup,
                    models,
                    save_node="10",
                    handlers={"VAEDecodeTiled": decode},
                    cache_keys=("7", "12"),
                )
                target = Path(row["output"])
                target.parent.mkdir(parents=True, exist_ok=True)
                save_animation(
                    frames, graph["10"]["inputs"], work / "output", save_clip, target
                )


if __name__ == "__main__":
    main()
