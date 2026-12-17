"""One-card execution that preserves FSDP parameter and FP64 RoPE semantics."""

from types import MethodType

import torch
import torch.nn.functional as F


def time_embedding(dim, position):
    # The source computes the phase in FP64 before the FP32 projection.
    half = dim // 2
    step = position.cpu().double()
    phase = torch.outer(step, torch.pow(10000, -torch.arange(half).to(step).div(half)))
    return torch.cat([phase.cos(), phase.sin()], dim=1).float().to(position.device)


def _cast_direct_parameters_pre(module, _inputs):
    saved = {}
    for name, parameter in module.named_parameters(recurse=False):
        if parameter.dtype == torch.float32:
            saved[name] = parameter.data
            parameter.data = parameter.data.to(torch.bfloat16)
    module._fp32_parameters = saved


def _cast_direct_parameters_post(module, _inputs, _output):
    saved = module.__dict__.pop("_fp32_parameters", {})
    for name, parameter in module.named_parameters(recurse=False):
        if name in saved:
            parameter.data = saved[name]


def _install_fsdp_parameter_read_cast(model):
    for module in model.modules():
        module.register_forward_pre_hook(_cast_direct_parameters_pre)
        module.register_forward_hook(_cast_direct_parameters_post, always_call=True)


def apply_rope(x, grid_sizes, freqs):
    """Apply the original complex128 rotation on CPU and keep padding intact."""
    device = x.device
    sequence = x.size(1)
    heads = x.size(2)
    half_channels = x.size(3) // 2
    split_freqs = freqs.split(
        [
            half_channels - 2 * (half_channels // 3),
            half_channels // 3,
            half_channels // 3,
        ],
        dim=1,
    )
    output = []
    for index, (frames, height, width) in enumerate(grid_sizes.tolist()):
        effective_sequence = frames * height * width
        cpu_values = x[index, :effective_sequence].detach().to("cpu").to(torch.float64)
        complex_values = torch.view_as_complex(
            cpu_values.reshape(effective_sequence, heads, -1, 2)
        )
        cpu_freqs = torch.cat(
            [
                split_freqs[0][:frames]
                .view(frames, 1, 1, -1)
                .expand(frames, height, width, -1),
                split_freqs[1][:height]
                .view(1, height, 1, -1)
                .expand(frames, height, width, -1),
                split_freqs[2][:width]
                .view(1, 1, width, -1)
                .expand(frames, height, width, -1),
            ],
            dim=-1,
        ).reshape(effective_sequence, 1, -1)
        rotated = torch.view_as_real(complex_values * cpu_freqs).flatten(2)
        if effective_sequence < sequence:
            rotated = torch.cat(
                [
                    rotated,
                    x[index, effective_sequence:].detach().to("cpu").to(torch.float64),
                ]
            )
        output.append(rotated)
    return torch.stack(output).float().to(device)


def self_attention(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16):
    batch, sequence = x.shape[:2]
    heads, head_dim = self.num_heads, self.head_dim
    q = self.norm_q(self.q(x)).view(batch, sequence, heads, head_dim)
    k = self.norm_k(self.k(x)).view(batch, sequence, heads, head_dim)
    v = self.v(x).view(batch, sequence, heads, head_dim)
    q = apply_rope(q, grid_sizes, freqs).to(dtype)
    k = apply_rope(k, grid_sizes, freqs).to(dtype)
    v = v.to(dtype)
    output = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
            scale=None,
        )
        .transpose(1, 2)
        .contiguous()
    )
    return self.o(output.flatten(2))


def _linear(linear, value):
    """Apply a source FP32 Linear using the BF16 tensor FSDP exposed."""

    weight = linear.weight.detach().to(torch.bfloat16).to(torch.float32)
    bias = None
    if linear.bias is not None:
        bias = linear.bias.detach().to(torch.bfloat16).to(torch.float32)
    return F.linear(value.to(torch.float32), weight, bias)


def _f32_time_embedding(module, value):
    x = _linear(module[0], value)
    x = F.silu(x)
    return _linear(module[2], x)


def _f32_time_projection(module, value):
    x = F.silu(value.to(torch.float32))
    return _linear(module[1], x)


def _fp32(value):
    return torch.autocast(value.device.type, dtype=torch.float32, enabled=False)


def block_forward(
    self,
    x,
    e,
    seq_lens,
    grid_sizes,
    freqs,
    context,
    context_lens,
):
    """Preserve the source block's FP32 additions without CUDA autocast."""
    assert e.dtype == torch.float32
    with _fp32(x):
        e = (self.modulation + e).float().chunk(6, dim=1)
    assert e[0].dtype == torch.float32

    with _fp32(x):
        attention_input = self.norm1(x).float() * (1 + e[1]) + e[0]
    y = self.self_attn(attention_input, seq_lens, grid_sizes, freqs)
    with _fp32(x):
        x = x.float() + y.float() * e[2]

    def cross_attn_ffn(value):
        cross = self.cross_attn(self.norm3(value), context, context_lens)
        with _fp32(value):
            value = value.float() + cross.float()
        y = self.ffn(self.norm2(value).float() * (1 + e[4]) + e[3])
        with _fp32(value):
            value = value.float() + y.float() * e[5]
        return value

    return cross_attn_ffn(x)


def head_forward(self, x, e):
    """Keep the source Head FP32 island while reading BF16 FSDP parameters."""
    assert e.dtype == torch.float32
    with _fp32(x):
        e = (self.modulation + e.unsqueeze(1)).float().chunk(2, dim=1)
        head_input = self.norm(x.float()) * (1 + e[1]) + e[0]
        x = _linear(self.head, head_input)
    return x


def dit_forward(self, x, t, context, seq_len, clip_fea=None, y=None):
    if self.model_type == "i2v" or self.model_type == "flf2v":
        assert clip_fea is not None and y is not None
    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

    x = [self.patch_embedding(value.unsqueeze(0)) for value in x]
    grid_sizes = torch.stack(
        [torch.tensor(value.shape[2:], dtype=torch.long) for value in x]
    )
    x = [value.flatten(2).transpose(1, 2) for value in x]
    seq_lens = torch.tensor([value.size(1) for value in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat(
        [
            torch.cat(
                [
                    value,
                    value.new_zeros(1, seq_len - value.size(1), value.size(2)),
                ],
                dim=1,
            )
            for value in x
        ]
    )

    with _fp32(t):
        time_input = time_embedding(self.freq_dim, t)
        e = _f32_time_embedding(self.time_embedding, time_input)
        e0 = _f32_time_projection(self.time_projection, e).unflatten(1, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32, (
            e.dtype,
            e0.dtype,
        )

    context = self.text_embedding(
        torch.stack(
            [
                torch.cat(
                    [
                        value,
                        value.new_zeros(self.text_len - value.size(0), value.size(1)),
                    ]
                )
                for value in context
            ]
        )
    )
    if clip_fea is not None:
        context = torch.concat([self.img_emb(clip_fea), context], dim=1)

    kwargs = {
        "e": e0,
        "seq_lens": seq_lens,
        "grid_sizes": grid_sizes,
        "freqs": self.freqs,
        "context": context,
        "context_lens": None,
    }
    for block in self.blocks:
        x = block(x, **kwargs)
    x = self.head(x, e)
    return [value.float() for value in self.unpatchify(x, grid_sizes)]


def patch_embedding(self, x):
    # A100 rounds the convolution to BF16 before adding the bias.
    with torch.autocast("mlu", enabled=False):
        features = F.conv3d(
            x.bfloat16(),
            self.weight,
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        return features + self.bias.view(1, -1, 1, 1, 1)


def prepare_dit(model):
    patch = model.patch_embedding
    patch.forward = MethodType(patch_embedding, patch)
    model.forward = MethodType(dit_forward, model)
    model.head.forward = MethodType(head_forward, model.head)
    for block in model.blocks:
        block.forward = MethodType(block_forward, block)
        block.self_attn.forward = MethodType(self_attention, block.self_attn)
    _install_fsdp_parameter_read_cast(model)
