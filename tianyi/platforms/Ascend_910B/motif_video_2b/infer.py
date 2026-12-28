"""Generate 121-frame Motif-Video clips on one Ascend 910B."""

from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu
from diffusers.models.transformers import transformer_motif_video
from diffusers.pipelines.motif_video import pipeline_motif_video

from tianyi.models.motif_video_2b import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


@lru_cache(maxsize=4)
def active_keys(mask):
    indices = mask.flatten().cpu().nonzero().flatten()
    if not len(indices):
        raise ValueError("Motif-Video requires at least one visible key")
    if torch.equal(indices, torch.arange(len(indices))):
        return len(indices)
    return indices.to(mask.device)


def attention(q, k, v, *, attn_mask, backend, parallel_config):
    if backend is not None or parallel_config is not None or q.size(0) != 1:
        raise ValueError("Motif-Video runs one clip on a single NPU")

    # All queries see the same keys. A dense mask would have 114k rows.
    if attn_mask is not None:
        if attn_mask.shape != (1, 1, 1, k.size(1)) or attn_mask.dtype != torch.bool:
            raise ValueError("Expected a broadcast Boolean key mask")
        keep = active_keys(attn_mask)
        if isinstance(keep, int):
            k, v = k[:, :keep], v[:, :keep]
        else:
            k, v = k.index_select(1, keep), v.index_select(1, keep)

    return torch_npu.npu_fusion_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        head_num=q.size(2),
        input_layout="BSND",
        scale=q.size(-1) ** -0.5,
        keep_prob=1.0,
        sparse_mode=0,
        inner_precise=0,
    )[0]


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    rope = pipe.transformer.rope
    forward = rope.forward

    @lru_cache(maxsize=1)
    def frequencies(shape, device):
        # The rotary grid uses FP64. Only its shape depends on the input.
        grid = forward(torch.empty(1, device="cpu").expand(shape))
        return tuple(t.to(device) for t in grid)

    rope.forward = lambda x: frequencies(x.shape, x.device)
    return pipe


def main():
    use_fp32()
    torch.set_num_threads(8)
    config = Path(infer.__file__).with_name("config.json")
    with (
        patch.object(transformer_motif_video, "dispatch_attention_fn", attention),
        patch.object(pipeline_motif_video, "randn_tensor", sfu_noise),
    ):
        run_cli(load_pipeline, config, device="npu:0", generator_device="npu:0")


if __name__ == "__main__":
    main()
