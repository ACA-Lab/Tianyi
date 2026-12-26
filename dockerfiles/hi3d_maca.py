"""C500 operators used by the original Hi3D inference pipeline."""

import av
import torch
from torch.nn.functional import scaled_dot_product_attention


def attention(query, key, value):
    multihead = query.ndim == 4
    if multihead:
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
    if query.size(-2) > 2048:
        # Keep the full key/value sequence for each query chunk.
        output = torch.cat(
            [
                scaled_dot_product_attention(chunk, key, value)
                for chunk in query.split(512, dim=-2)
            ],
            dim=-2,
        )
    else:
        output = scaled_dot_product_attention(query, key, value)
    return output.transpose(1, 2) if multihead else output


def write_video(path, frames, fps, options):
    with av.open(path, "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = frames.shape[2]
        stream.height = frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = options
        for image in frames.numpy():
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
