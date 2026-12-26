"""Run the Nunchaku INT4 FLUX blocks on MLU."""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .layout import require_mlu
from .linear import MLUAWQ, MLUW4A4


def norm(x):
    return F.layer_norm(x, (x.shape[-1],), eps=1e-6)


def gelu(x):
    a = x.float()
    return (a * (0.5 + 0.5 * torch.tanh(0.79788456 * (a + 0.044715 * a * a * a)))).to(
        x.dtype
    )


def silu(x):
    return (x.float() * torch.sigmoid(x.float())).to(x.dtype)


def mod(x, scale, bias):
    assert x.dtype == scale.dtype == bias.dtype == torch.bfloat16
    shifted_scale = (scale + 0.0).to(x.dtype)
    product = (x * shifted_scale.unsqueeze(1)).to(x.dtype)
    return (product + (bias if bias.ndim == x.ndim else bias.unsqueeze(1))).to(x.dtype)


def unpack_rope(p):
    require_mlu(p)
    b, m, d = p.shape
    # Inverse official NunchakuFluxTransformerBlocks.pack_rotemb, no numerical change.
    return (
        p.reshape(b, m // 16, d // 8, 8, 4, 2, 2)
        .permute(0, 1, 2, 5, 3, 4, 6)
        .contiguous()
        .reshape(b, m // 16, d // 8, 16, 8)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .reshape(b, m, d // 2, 2)
    )


def qkv_rms_rope(qkv, weightq, weightk, rope):
    b, s, _ = qkv.shape
    parts = qkv.reshape(b, s, 3, 24, 128).unbind(2)
    out = []
    trig = rope[:, :s].unsqueeze(2)
    sn, cs = trig[..., 0], trig[..., 1]
    for i, x in enumerate(parts):
        if i < 2:
            weight = weightq if i == 0 else weightk
            a = x.float()
            a = (
                a
                * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6)
                * weight.float()
            ).to(x.dtype)
            a = a.reshape(b, s, 24, 64, 2).float()
            u, v = a.unbind(-1)
            x = (
                torch.stack((u * cs - v * sn, u * sn + v * cs), -1)
                .flatten(-2)
                .to(x.dtype)
            )
        out.append(x.transpose(1, 2).contiguous())
    return out


def attention(parts):
    q, k, v = parts
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], 3072)


class QuantizedFluxModel:
    image_token_counts = (4096,)

    def init(self, use_fp4, offload, bf16, device):
        assert not use_fp4 and not offload and bf16 and device == 0
        self.device = torch.device("mlu:0")
        self.state = {}
        self.layers = {}

    def isBF16(self):
        return True

    def loadDict(self, state, strict=True):
        assert not self.state, (
            "runtime LoRA updates not selected in official first case"
        )
        self.state = {k: v.to(self.device) for k, v in state.items()}
        assert all(v.device.type == "mlu" for v in self.state.values())
        prefixes = sorted(
            k.removesuffix(".qweight") for k in self.state if k.endswith(".qweight")
        )
        for prefix in prefixes:
            self.layers[prefix] = (
                MLUAWQ(self.state, prefix)
                if self.state[prefix + ".qweight"].dtype == torch.int32
                else MLUW4A4(self.state, prefix)
            )

    def reset(self):
        self.layers = {}
        self.state = {}

    def setAttentionImpl(self, impl, fn):
        assert impl == "flashattn2" or impl == 0, impl

    def set_residual_callback(self, callback):
        assert callback is None

    def linear(self, p, x, **kwargs):
        return self.layers[p](x, **kwargs)

    def modulation(self, p, x, emb, parts):
        z = self.linear(p + ".linear", silu(emb))
        chunks = z.reshape(z.shape[0], 3072, parts).unbind(-1)
        return (mod(norm(x), chunks[1], chunks[0]), *chunks[2:])

    def qkv(self, p, x, rope):
        value = self.linear(p + ".qkv_proj", x)
        return qkv_rms_rope(
            value,
            self.state[p + ".norm_q.weight"],
            self.state[p + ".norm_k.weight"],
            rope,
        )

    def mlp(self, p, x, context=False):
        pre = ".mlp_context_fc" if context else ".mlp_fc"
        return self.linear(
            p + pre + "2", gelu(self.linear(p + pre + "1", x)), gelu_input=True
        )

    def double_block(self, i, img, txt, emb, ri, rt):
        p = f"transformer_blocks.{i}"
        ni, gi, shi, sci, gmi = self.modulation(p + ".norm1", img, emb, 6)
        nt, gt, sht, sct, gmt = self.modulation(p + ".norm1_context", txt, emb, 6)
        qi = qkv_rms_rope(
            self.linear(p + ".qkv_proj", ni),
            self.state[p + ".norm_q.weight"],
            self.state[p + ".norm_k.weight"],
            ri,
        )
        qt = qkv_rms_rope(
            self.linear(p + ".qkv_proj_context", nt),
            self.state[p + ".norm_added_q.weight"],
            self.state[p + ".norm_added_k.weight"],
            rt,
        )
        joined = [torch.cat([a, b], dim=2).contiguous() for a, b in zip(qi, qt)]
        att = attention(joined)
        oi, ot = att[:, : img.shape[1]], att[:, img.shape[1] :]
        img = mod(self.linear(p + ".out_proj", oi), gi, img)
        txt = mod(self.linear(p + ".out_proj_context", ot), gt, txt)
        img = mod(self.mlp(p, mod(norm(img), sci, shi)), gmi, img)
        txt = mod(self.mlp(p, mod(norm(txt), sct, sht), True), gmt, txt)
        return img, txt

    def single_block(self, i, x, emb, rope):
        p = f"single_transformer_blocks.{i}"
        n, gate = self.modulation(p + ".norm", x, emb, 3)
        att = attention(self.qkv(p, n, rope))
        a = self.linear(p + ".out_proj", att)
        b = self.mlp(p, n)
        out = mod((a + b).to(x.dtype), gate, x)
        return out

    def forward(
        self,
        img,
        txt,
        emb,
        ri,
        rt,
        rs,
        control=None,
        single_control=None,
        skip_first_layer=False,
    ):
        assert control is None and single_control is None and not skip_first_layer
        for t in (img, txt, emb, ri, rt, rs):
            require_mlu(t)
        assert (
            img.shape[0] == txt.shape[0] == emb.shape[0] == 1
            and img.shape[1] in self.image_token_counts
            and txt.shape[1] == 512
        )
        ri, rt, rs = map(unpack_rope, (ri, rt, rs))
        for i in range(19):
            img, txt = self.double_block(i, img, txt, emb, ri, rt)
        x = torch.cat([txt, img], 1)
        for i in range(38):
            x = self.single_block(i, x, emb, rs)
        assert torch.isfinite(x).all()
        return x
