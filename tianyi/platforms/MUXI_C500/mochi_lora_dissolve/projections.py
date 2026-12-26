"""Apply the C500 accumulation order to Mochi's text and time embeddings."""

from collections import deque
from copy import deepcopy

import torch

from tianyi.platforms.MUXI_C500._matmul import matmul


def project(x, layer):
    return matmul(x, layer.weight.T.unsqueeze(0)).bfloat16()


def install_attention(layer, lengths, first):
    attention = deepcopy(layer).cpu()

    def project_tokens(module, inputs, output):
        n = lengths[-1]
        output[:, :n] = project(inputs[0][:, :n], module)

    for name in ("q", "k", "v", "o"):
        getattr(attention.SelfAttention, name).register_forward_hook(project_tokens)

    def to_cpu(value):
        return value.cpu() if torch.is_tensor(value) else value

    def forward(hidden_states, *args, **kwargs):
        args = tuple(map(to_cpu, args))
        kwargs = {key: to_cpu(value) for key, value in kwargs.items()}
        if first:
            mask = kwargs["attention_mask"] if "attention_mask" in kwargs else args[0]
            lengths.append(int((mask == 0).sum()))
        result = attention(hidden_states.cpu(), *args, **kwargs)
        return tuple(
            value.to(hidden_states.device) if torch.is_tensor(value) else value
            for value in result
        )

    layer.forward = forward


def install_feed_forward(layer, lengths):
    cpu_layer = deepcopy(layer).cpu()
    dense = cpu_layer.DenseReluDense

    def update_tokens(module, inputs, output):
        n = lengths[-1]
        x = inputs[0][:, :n].cpu().contiguous()
        h = cpu_layer.layer_norm(x)
        gate = dense.act(project(h, dense.wi_0)) * project(h, dense.wi_1)

        # Round each partial sum to BF16 before adding the next group.
        total = 0
        for part, weight in zip(gate.split(3456, -1), dense.wo.weight.split(3456, 1)):
            total = (total + matmul(part, weight.T.unsqueeze(0))).bfloat16()
        output[:, :n] = (x + total).to(output.device)

    layer.register_forward_hook(update_tokens)


def linear(layer, x):
    return (matmul(x, layer.weight.T) + layer.bias.cpu().float()).bfloat16()


def time_input(layer, inputs, output):
    chunks = zip(inputs[0].chunk(4, 1), layer.weight.chunk(4, 1))
    parts = torch.stack([matmul(x, weight.T) for x, weight in chunks])
    return (parts.bfloat16().sum(0) + layer.bias.cpu()).to(output.device)


def time_output(layer, inputs, output):
    return linear(layer, inputs[0]).to(output.device)


def install_projections(pipe):
    # T5 encodes the positive prompt first. Mochi batches the negative one first.
    lengths = deque(maxlen=2)
    encoder = pipe.text_encoder.encoder
    for index, block in enumerate(encoder.block):
        attention, feed_forward = block.layer
        install_attention(attention, lengths, first=index == 0)
        install_feed_forward(feed_forward, lengths)

    norm = deepcopy(encoder.final_layer_norm).cpu()
    encoder.final_layer_norm.forward = lambda x: norm(x.cpu()).to(x.device)

    def caption(layer, inputs, output):
        positive, negative = lengths
        x = inputs[0]
        tokens = torch.cat((x[0, :negative], x[1, :positive]))
        result = linear(layer, tokens).to(output.device)
        output[0, :negative] = result[:negative]
        output[1, :positive] = result[negative:]

    embedding = pipe.transformer.time_embed
    embedding.caption_proj.register_forward_hook(caption)
    embedding.timestep_embedder.linear_1.register_forward_hook(time_input)
    embedding.timestep_embedder.linear_2.register_forward_hook(time_output)
