"""Generate an image with Van Gogh Diffusion on MLU590."""

import hashlib
from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import cache_directory
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run
from tianyi.platforms.MLU_590.sdxl_precision import convolve

FREQUENCY_SHA256 = "d4774e435f071b43fcec87b71dfcfcf494974169284a9db48f49f895ab5c314b"


def time_embedding(frequencies, timesteps):
    angles = timesteps[:, None].float() * frequencies
    # Reduce by pi/2 in parts to keep the low bits of large timesteps.
    q = (angles * 0.6366197466850281).round()
    r = (angles - q * 1.5703125) - q * 0.0004837512969970703125
    r = torch.addcmul(r, q, torch.full_like(r, -7.549789415861596e-08))
    r = torch.addcmul(r, q, torch.full_like(r, -5.390302953474238e-15))
    square = r * r

    def polynomial(value, coefficient):
        return torch.addcmul(torch.full_like(r, coefficient), value, square)

    sin = polynomial(torch.full_like(r, -0.00019574658654164523), 0.00833270326256752)
    sin = polynomial(sin, -0.16666662693023682)
    sin = torch.addcmul(r, sin, square * r)
    cos = polynomial(torch.full_like(r, 2.4279579520225525e-05), -0.0013887860113754869)
    cos = polynomial(cos, 0.041666727513074875)
    cos = polynomial(cos, -0.4999999701976776)
    cos = polynomial(cos, 1.0)

    quadrant = q - 4 * (q * 0.25).floor()
    odd = (quadrant == 1) | (quadrant == 3)
    sine = torch.where(odd, cos, sin)
    cosine = torch.where(odd, sin, cos)
    cosine = torch.where((quadrant == 1) | (quadrant == 2), -cosine, cosine)
    sine = torch.where(quadrant >= 2, -sine, sine)
    return torch.cat([cosine, sine], dim=-1)


def project(layer, value):
    # Round each 128-channel partial product before accumulating in FP32.
    result = None
    for x, weight in zip(value.split(128, -1), layer.weight.split(128, -1)):
        part = F.linear(x.contiguous(), weight.contiguous()).float()
        result = part if result is None else result + part
    output = result.half()
    return output if layer.bias is None else output + layer.bias


def load_pipeline(config):
    raw = (cache_directory() / "freq320.f32").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FREQUENCY_SHA256:
        raise ValueError(
            "Rebuild the timestep frequencies with scripts.build_mlu590_sincos"
        )
    torch.set_num_threads(4)
    pipe = load_pretrained(config)
    unet = pipe.unet
    frequencies = torch.frombuffer(bytearray(raw), dtype=torch.float32).to("mlu:0")
    unet.time_proj.forward = partial(time_embedding, frequencies)
    use_centered_group_norm(unet)
    for name, layer in unet.named_modules():
        if type(layer) is torch.nn.Conv2d and layer.bias is not None:
            layer.forward = partial(convolve, layer)
        elif layer is unet.time_embedding.linear_1 or (
            name.endswith(("attn2.to_k", "attn2.to_v"))
            and layer.in_features == 768
            and layer.out_features == 320
        ):
            layer.forward = partial(project, layer)
    return pipe


if __name__ == "__main__":
    run(
        "van_gogh_diffusion",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
