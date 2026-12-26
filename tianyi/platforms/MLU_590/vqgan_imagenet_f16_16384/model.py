"""Native Torch implementation of the Flax VQGAN encoder, codebook and decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        if in_ch != out_ch:
            self.nin_shortcut = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        r = x if not hasattr(self, "nin_shortcut") else self.nin_shortcut(x)
        return h + r


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch, eps=1e-6)
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Conv2d(ch, ch, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.proj_out = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        h = self.norm(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, hh * ww).transpose(1, 2)
        k = k.reshape(b, c, hh * ww).transpose(1, 2)
        v = v.reshape(b, c, hh * ww).transpose(1, 2)
        attn = torch.softmax(
            torch.matmul(q, k.transpose(1, 2)) * (float(c) ** -0.5), dim=-1
        )
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, c, hh, ww)
        return self.proj_out(out) + x


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class DownBlock(nn.Module):
    def __init__(self, cfg, block_idx, curr_res):
        super().__init__()
        in_ch_mult = (1,) + tuple(cfg["ch_mult"])
        block_in = cfg["ch"] * in_ch_mult[block_idx]
        block_out = cfg["ch"] * cfg["ch_mult"][block_idx]
        blocks = []
        attns = []
        for _ in range(cfg["num_res_blocks"]):
            blocks.append(ResBlock(block_in, block_out))
            block_in = block_out
            if curr_res in cfg["attn_resolutions"]:
                attns.append(AttnBlock(block_in))
        self._n_block = len(blocks)
        self._n_attn = len(attns)
        for i, b in enumerate(blocks):
            setattr(self, "block_%d" % i, b)
        for i, a in enumerate(attns):
            setattr(self, "attn_%d" % i, a)
        self.downsample = (
            Downsample(block_in) if block_idx != cfg["num_resolutions"] - 1 else None
        )

    def forward(self, x):
        # Flax applies every attention block after each residual block.
        for i in range(self._n_block):
            blk = getattr(self, "block_%d" % i)
            x = blk(x)
            for j in range(self._n_attn):
                x = getattr(self, "attn_%d" % j)(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, cfg, block_idx, curr_res):
        super().__init__()
        if block_idx == cfg["num_resolutions"] - 1:
            block_in = cfg["ch"] * cfg["ch_mult"][-1]
        else:
            block_in = cfg["ch"] * cfg["ch_mult"][block_idx + 1]
        block_out = cfg["ch"] * cfg["ch_mult"][block_idx]
        blocks = []
        attns = []
        for _ in range(cfg["num_res_blocks"] + 1):
            blocks.append(ResBlock(block_in, block_out))
            block_in = block_out
            if curr_res in cfg["attn_resolutions"]:
                attns.append(AttnBlock(block_in))
        self._n_block = len(blocks)
        self._n_attn = len(attns)
        for i, b in enumerate(blocks):
            setattr(self, "block_%d" % i, b)
        for i, a in enumerate(attns):
            setattr(self, "attn_%d" % i, a)
        self.upsample = Upsample(block_in) if block_idx != 0 else None

    def forward(self, x):
        for i in range(self._n_block):
            blk = getattr(self, "block_%d" % i)
            x = blk(x)
            for j in range(self._n_attn):
                x = getattr(self, "attn_%d" % j)(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class MidBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block_1 = ResBlock(ch, ch)
        self.attn_1 = AttnBlock(ch)
        self.block_2 = ResBlock(ch, ch)

    def forward(self, x):
        x = self.block_1(x)
        x = self.attn_1(x)
        return self.block_2(x)


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.conv_in = nn.Conv2d(cfg["in_channels"], cfg["ch"], 3, padding=1)
        levels = []
        curr_res = cfg["resolution"]
        for i in range(cfg["num_resolutions"]):
            levels.append(DownBlock(cfg, i, curr_res))
            if i != cfg["num_resolutions"] - 1:
                curr_res //= 2
        self._n_down = len(levels)
        for i, b in enumerate(levels):
            setattr(self, "down_%d" % i, b)
        mid_ch = cfg["ch"] * cfg["ch_mult"][-1]
        self.mid = MidBlock(mid_ch)
        self.norm_out = nn.GroupNorm(32, mid_ch, eps=1e-6)
        self.conv_out = nn.Conv2d(
            mid_ch,
            2 * cfg["z_channels"] if cfg["double_z"] else cfg["z_channels"],
            3,
            padding=1,
        )

    def forward(self, x):
        x = self.conv_in(x)
        for i in range(self._n_down):
            blk = getattr(self, "down_%d" % i)
            x = blk(x)
        x = self.mid(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        block_in = cfg["ch"] * cfg["ch_mult"][cfg["num_resolutions"] - 1]
        curr_res = cfg["resolution"] // 2 ** (cfg["num_resolutions"] - 1)
        self.conv_in = nn.Conv2d(cfg["z_channels"], block_in, 3, padding=1)
        self.mid = MidBlock(block_in)
        ups = []
        for i_level in reversed(range(cfg["num_resolutions"])):
            ups.append((i_level, UpBlock(cfg, i_level, curr_res)))
            if i_level != 0:
                curr_res *= 2
        for i, b in ups:
            setattr(self, "up_%d" % i, b)
        self.num_resolutions = cfg["num_resolutions"]
        final_ch = cfg["ch"] * cfg["ch_mult"][0]
        self.norm_out = nn.GroupNorm(32, final_ch, eps=1e-6)
        self.conv_out = nn.Conv2d(final_ch, cfg["out_ch"], 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        x = self.mid(x)
        for i in reversed(range(self.num_resolutions)):
            x = getattr(self, "up_%d" % i)(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class VQModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.quantize = nn.Embedding(cfg["n_embed"], cfg["embed_dim"])
        self.quant_conv = nn.Conv2d(cfg["z_channels"], cfg["embed_dim"], 1)
        self.post_quant_conv = nn.Conv2d(cfg["embed_dim"], cfg["z_channels"], 1)

    def encode(self, x):
        h = self.quant_conv(self.encoder(x))
        b, c, hh, ww = h.shape
        # Flax flattens NHWC spatial tokens; NCHW must be permuted first.
        z = h.permute(0, 2, 3, 1).reshape(-1, c)
        emb = self.quantize.weight
        dist = (
            (z * z).sum(1, keepdim=True)
            + (emb * emb).sum(1).unsqueeze(0)
            - 2 * torch.matmul(z, emb.t())
        )
        idx = dist.argmin(dim=1)
        return idx.reshape(b, hh * ww)

    def decode_code(self, idx):
        z = (
            self.quantize(idx.reshape(-1))
            .reshape(idx.shape[0], 16, 16, -1)
            .permute(0, 3, 1, 2)
        )
        return self.decoder(self.post_quant_conv(z))
