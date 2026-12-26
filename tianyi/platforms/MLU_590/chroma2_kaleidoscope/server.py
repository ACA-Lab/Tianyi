"""Match the BF16 rounding and attention layout of Chroma2 on A100."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def supported(layer, x):
    return (
        x.device.type == "mlu"
        and x.dtype == torch.bfloat16
        and x.size(-1) == 128
        and layer.eps is None
        and layer.weight is not None
        and layer.weight.shape == (128,)
        and not getattr(layer, "weight_function", None)
        and not layer.training
    )


def normalize(x, weight):
    # Round to BF16 before multiplying by the learned scale.
    with torch.autocast("mlu", enabled=False):
        values = x.float()
        inv_rms = torch.rsqrt(
            values.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps
        )
        return (values * inv_rms).to(x.dtype) * weight.to(x)


def prepare():
    from comfy.ldm.flux import layers, math
    from comfy.ops import CastBiasWeightContext, run_every_op

    original_norm = layers.QKNorm.forward
    rotate = math.apply_rope

    def project(layer, x):
        run_every_op()
        if getattr(layer, "comfy_cast_weights", False):
            with CastBiasWeightContext(layer, x, offloadable=True) as (weight, _):
                return normalize(x, weight)
        return normalize(x, layer.weight)

    def qk_norm(self, q, k, v):
        if not (supported(self.query_norm, q) and supported(self.key_norm, k)):
            return original_norm(self, q, k, v)
        return project(self.query_norm, q).to(v), project(self.key_norm, k).to(v)

    def apply_rope(xq, xk, freqs_cis):
        q, k = rotate(xq, xk, freqs_cis)
        if q.device.type == "mlu" and q.dtype == torch.bfloat16:
            return q.contiguous(), k.contiguous()
        return q, k

    layers.QKNorm.forward = qk_norm
    math.apply_rope = apply_rope


if __name__ == "__main__":
    run(prepare)
