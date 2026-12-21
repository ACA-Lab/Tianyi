"""Run the Klein transformer with packed 2-bit projections on C500."""

import math

import torch
from torch.nn import functional as F

from .quantization import ImageProjection

bf = torch.bfloat16


def mlx_bf16_silu(x):
    # MLX 0.31.1 CUDA, compile disabled. Round each primitive to BF16.
    e = x.float().abs().exp().to(x.dtype)
    d = (1.0 + e.float()).to(x.dtype)
    q = d.float().reciprocal().to(x.dtype)
    sig = torch.where(x < 0, q, (1.0 - q.float()).to(x.dtype))
    return x * sig


def mlx_attention(q, k, v):
    scale = q.new_tensor(128**-0.5)
    kt = k.float().transpose(-1, -2)
    v = v.float()
    parts = []
    for block in q.split(128, dim=-2):
        logits = ((block * scale).float() @ kt).to(bf)
        weights = logits.float().softmax(-1).to(bf)
        parts.append((weights.float() @ v).to(bf))
    return torch.cat(parts, dim=-2)


@torch.inference_mode()
def project_text(txt, weight):
    x = txt.detach().cpu().float()
    w = weight.detach().cpu().float()
    left = F.linear(x[..., :3840], w[:, :3840]).to(bf)
    right = F.linear(x[..., 3840:], w[:, 3840:])
    return (left.float() + right).to(bf).to(txt.device)


class Klein:
    def __init__(self, weights, device):
        self.weights = weights
        self.device = device
        self.projections = {
            name.removesuffix(".scales"): ImageProjection(
                weights, name.removesuffix(".scales"), device
            )
            for name in weights
            if name.endswith(".scales")
        }

    def linear(self, x, name):
        if name in self.projections:
            return self.projections[name](x)
        return F.linear(x.float(), self.weights[name + ".weight"].float()).to(bf)

    def qkv(self, values, k, added=False):
        out = []
        for key, v in zip("qkv", values):
            v = v.reshape(1, -1, 24, 128).transpose(1, 2)
            if key != "v":
                w = self.weights[
                    k + ".norm_" + ("added_" if added else "") + key + ".weight"
                ].to(v.device)
                v = v.float()
                v = (
                    v
                    * torch.rsqrt(v.square().sum(-1, keepdim=True) / 128 + 1e-6)
                    * w.float()
                )
            out.append(v)
        return out

    @torch.inference_mode()
    def __call__(self, img, txt, step, h=64, w=64):
        img = img.cpu()
        dev = img.device
        n = txt.shape[1]
        coords = torch.zeros((n + h * w, 4), device=dev)
        coords[:n, 3] = torch.arange(n, device=dev)
        coords[n:, 1] = torch.arange(h, device=dev).repeat_interleave(w)
        coords[n:, 2] = torch.arange(w, device=dev).repeat(h)
        angles = (
            coords[..., None]
            * (1 / (2000 ** (torch.arange(16, device=dev).float() / 16)))
        ).flatten(1)
        cs, sn = angles.cos(), angles.sin()

        def rope(v):
            a, b = v.float().reshape(*v.shape[:-1], 64, 2).unbind(-1)
            return (
                torch.stack([a * cs - b * sn, b * cs + a * sn], -1).flatten(-2).to(bf)
            )

        def attend(q, k, v):
            y = mlx_attention(rope(q), rope(k), v)
            return y.transpose(1, 2).reshape(1, -1, 3072)

        def norm(x, shift, scale):
            return (
                F.layer_norm(x.float(), (3072,), eps=1e-6).to(bf) * (1 + scale) + shift
            )

        def swiglu(x):
            a, b = x.chunk(2, -1)
            return torch.cat(
                [
                    mlx_bf16_silu(u) * v
                    for u, v in zip(a.split(256, dim=1), b.split(256, dim=1))
                ],
                dim=1,
            )

        t = torch.as_tensor(step, device=dev, dtype=bf).reshape(1, 1)
        t = t * torch.where(t <= 1, 1000.0, 1.0).to(bf)
        pos = t.float() * torch.exp(
            -math.log(10000.0) * torch.arange(128, device=dev).float() / 128
        )
        key = "time_guidance_embed.timestep_embedder.linear_"

        # Native time projections use the FP32 sinusoid and return FP32 until ModelConfig.precision.
        def time_linear(v, layer):
            weight = self.weights[key + layer + ".weight"].to(
                device=dev, dtype=torch.float32
            )
            return F.linear(v, weight)

        h_time = time_linear(torch.cat([pos.cos(), pos.sin()], -1), "1")
        time_out = time_linear(F.silu(h_time), "2")
        temb = mlx_bf16_silu(time_out.to(bf)).flatten()
        mod = [
            self.linear(temb, "double_stream_modulation_" + k + ".linear").chunk(6)
            for k in ("txt", "img")
        ]
        single = self.linear(temb, "single_stream_modulation.linear").chunk(3)
        scale, shift = self.linear(temb, "norm_out.linear").chunk(2)
        # A100 context projection: two equal reductions, BF16 store between them.
        weight = self.weights["context_embedder.weight"]
        txt_path = project_text(txt, weight)
        paths = [txt_path, self.linear(img, "x_embedder")]
        for i in range(5):
            base = f"transformer_blocks.{i}."
            a = base + "attn"
            qkvs = []
            for j, x in enumerate(paths):
                u = norm(x, *mod[j][:2])
                names = (
                    ("add_q_proj", "add_k_proj", "add_v_proj")
                    if not j
                    else ("to_q", "to_k", "to_v")
                )
                qkvs.append(
                    self.qkv(
                        [self.linear(u, a + "." + name) for name in names], a, j == 0
                    )
                )
            result = attend(*(torch.cat(pair, 2) for pair in zip(*qkvs)))
            for j, att in enumerate([result[:, :n], result[:, n:]]):
                gate, b, s, g = mod[j][2:]
                x = paths[j] + gate * self.linear(
                    att, a + (".to_out.0" if j else ".to_add_out")
                )
                ff = base + ("ff." if j else "ff_context.")
                paths[j] = x + g * self.linear(
                    swiglu(self.linear(norm(x, b, s), ff + "linear_in")),
                    ff + "linear_out",
                )
        x = torch.cat(paths, 1)
        for i in range(20):
            a = f"single_transformer_blocks.{i}.attn"
            v = self.linear(norm(x, *single[:2]), a + ".to_qkv_mlp_proj")
            att = attend(*self.qkv(v[..., :9216].chunk(3, -1), a))
            x = x + single[2] * self.linear(
                torch.cat([att, swiglu(v[..., 9216:])], -1), a + ".to_out"
            )
        result = self.linear(norm(x[:, n:], shift, scale), "proj_out")
        return result.to(self.device)
