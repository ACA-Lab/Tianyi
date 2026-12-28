"""Attention and conditioning noise for video diffusion on Ascend."""

import av
import torch
import torch.nn.functional as F

from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


class VideoNoise(PhiloxNoise):
    def like(self, frames):
        # A view of the video can have a channel stride larger than a frame.
        stride = torch.empty_like(frames, device="cpu").stride()
        noise = self(frames.shape, device="cpu", dtype=frames.dtype)
        return noise.as_strided(frames.shape, stride).to(frames.device)


def attention(q, k, v, attn_mask=None):
    if attn_mask is not None:
        raise ValueError("Video diffusion expects unmasked attention")
    batch, heads, length, width = q.shape
    if k.size(-2) == 1:
        return v.expand_as(q)
    if (
        q.device.type == "npu"
        and width <= 256
        and q.dtype == torch.float16
        and length >= 128
    ):
        import torch_npu

        return torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            heads,
            "BNSD",
            scale=width**-0.5,
            keep_prob=1.0,
        )[0]

    if length <= 64:
        chunks = zip(q.split(2048), k.split(2048), v.split(2048))
        return torch.cat([F.scaled_dot_product_attention(*chunk) for chunk in chunks])
    # Bound the score matrix to 16M elements while retaining all keys.
    rows = max(1, 2**24 // (batch * heads * k.size(-2)))
    return torch.cat(
        [F.scaled_dot_product_attention(block, k, v) for block in q.split(rows, dim=2)],
        dim=2,
    )


def write_video(path, tensor, fps, options):
    with av.open(path, "w") as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.height, stream.width = tensor.shape[1:3]
        stream.pix_fmt = "yuv420p"
        stream.options = options
        for rgb in tensor.numpy():
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
