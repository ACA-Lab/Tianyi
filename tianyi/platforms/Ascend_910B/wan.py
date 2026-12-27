"""Wan attention and video patch projection on Ascend."""

from types import MethodType

import torch
import torch.nn.functional as F


def flash_attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if window_size != (-1, -1) or (
        k_lens is not None and not (k_lens == k.shape[1]).all()
    ):
        raise ValueError("Wan-Alpha expects full attention over the padded sequence")
    q, k, v = (t.transpose(1, 2).contiguous().bfloat16() for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()


def single_attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    """Attend to one Wan video. HuMo groups unpadded audio keys by frame."""
    if tuple(window_size) != (-1, -1) or (k_lens is not None and q.shape[0] != 1):
        raise ValueError("Expected full attention with at most one key length")
    if k_lens is not None:
        length = int(k_lens.item())
        k, v = k[:, :length], v[:, :length]
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    query, key, value = (t.to(dtype).transpose(1, 2).contiguous() for t in (q, k, v))
    output = F.scaled_dot_product_attention(query, key, value)
    return output.transpose(1, 2).to(q.dtype)


def rotate_pairs(x, freqs):
    """Keep the complex frequency table on CPU and rotate real FP32 pairs on NPU."""
    real, imag = x.unbind(-1)
    cos, sin = torch.view_as_real(freqs).float().to(x.device).unbind(-1)
    return torch.stack((real * cos - imag * sin, imag * cos + real * sin), -1).flatten(
        2
    )


def project_patches(layer, x):
    """Round each 1 × 2 × 2 patch projection to BF16 before adding the bias."""
    batch, channels, frames, height, width = x.shape
    patches = x.bfloat16().unfold(3, 2, 2).unfold(4, 2, 2)
    patches = patches.permute(0, 2, 3, 4, 5, 6, 1).reshape(-1, 4 * channels)
    weights = layer.weight.permute(0, 2, 3, 4, 1).flatten(1)
    projected = patches @ weights.T + layer.bias
    features = projected.view(batch, frames, height // 2, width // 2, -1)
    return features.permute(0, 4, 1, 2, 3).contiguous()


def project_umt5(layer, inputs):
    # Round each partial sum to BF16 at the A100 UMT5 reduction boundaries.
    weight = layer.weight
    step = 1408 if weight.shape == (4096, 4096) else 3456
    total = None
    for start in range(0, weight.shape[1], step):
        cols = slice(start, start + step)
        part = F.linear(inputs[..., cols].float(), weight[:, cols].float())
        total = (part if total is None else part + total.float()).bfloat16()
    return total


def split_umt5(encoder, projection=project_umt5):
    for block in encoder.blocks:
        attn = block.attn
        for layer in (attn.q, attn.k, attn.v, attn.o, block.ffn.fc2):
            layer.forward = MethodType(projection, layer)


def write_video(filename, video_tensor, fps, video_codec="libx264", options=None):
    """Encode uint8 RGB frames with the same PyAV settings as torchvision."""
    import av

    with av.open(str(filename), mode="w") as output:
        stream = output.add_stream(video_codec, rate=int(fps))
        stream.height, stream.width = video_tensor.shape[1:3]
        stream.pix_fmt = "yuv420p"
        stream.options = options or {}
        for pixels in video_tensor.contiguous().numpy():
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
