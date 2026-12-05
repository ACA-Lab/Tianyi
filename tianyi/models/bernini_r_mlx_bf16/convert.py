"""Convert Bernini-R's MLX weights to the native renderer's tensor layouts."""

import json

import torch
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import UMT5Config, UMT5EncoderModel

EXPERT_PREFIXES = {
    "text_embedding_0": "condition_embedder.text_embedder.linear_1",
    "text_embedding_1": "condition_embedder.text_embedder.linear_2",
    "time_embedding_0": "condition_embedder.time_embedder.linear_1",
    "time_embedding_1": "condition_embedder.time_embedder.linear_2",
    "time_projection": "condition_embedder.time_proj",
    "head.head": "proj_out",
    "patch_embedding_proj": "patch_embedding",
}
EXPERT_BLOCK_PREFIXES = {
    **{
        f"{source}.{projection}": f"{target}.{name}"
        for source, target in (("self_attn", "attn1"), ("cross_attn", "attn2"))
        for projection, name in (
            ("q", "to_q"),
            ("k", "to_k"),
            ("v", "to_v"),
            ("o", "to_out.0"),
            ("norm_q", "norm_q"),
            ("norm_k", "norm_k"),
        )
    },
    "ffn.fc1": "ffn.net.0.proj",
    "ffn.fc2": "ffn.net.2",
    "norm3": "norm2",
}
T5_NAMES = {
    **{f"attn.{key}": f"layer.0.SelfAttention.{key}" for key in ("q", "k", "v", "o")},
    "pos_embedding.embedding": "layer.0.SelfAttention.relative_attention_bias",
    "norm1": "layer.0.layer_norm",
    "norm2": "layer.1.layer_norm",
    "ffn.gate_proj": "layer.1.DenseReluDense.wi_0",
    "ffn.fc1": "layer.1.DenseReluDense.wi_1",
    "ffn.fc2": "layer.1.DenseReluDense.wo",
}
VAE_RESIDUAL = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}


def expert_key(key):
    if key == "head.modulation":
        return "scale_shift_table"
    if key.startswith("blocks."):
        _, block, tail = key.split(".", 2)
        if tail == "modulation":
            return f"blocks.{block}.scale_shift_table"
        prefix, parameter = tail.rsplit(".", 1)
        return f"blocks.{block}.{EXPERT_BLOCK_PREFIXES[prefix]}.{parameter}"
    prefix, parameter = key.rsplit(".", 1)
    return f"{EXPERT_PREFIXES[prefix]}.{parameter}"


def t5_key(key):
    if key == "token_embedding.weight":
        return "shared.weight"
    if key == "norm.weight":
        return "encoder.final_layer_norm.weight"
    _, block, tail = key.split(".", 2)
    prefix, parameter = tail.rsplit(".", 1)
    return f"encoder.block.{block}.{T5_NAMES[prefix]}.{parameter}"


def vae_key(key):
    side, tail = key.split(".", 1)
    if side in ("conv1", "conv2"):
        layer = {"conv1": "quant_conv", "conv2": "post_quant_conv"}[side]
        return f"{layer}.{tail}"
    section, tail = tail.split(".", 1)
    if section == "conv1":
        return f"{side}.conv_in.{tail}"
    if section == "head":
        index, parameter = tail.split(".", 1)
        layer = {"0": "norm_out", "2": "conv_out"}[index]
        return f"{side}.{layer}.{parameter}"
    if section == "middle":
        index, parameter = tail.split(".", 1)
        if index == "1":
            return f"{side}.mid_block.attentions.0.{parameter}"
        number, parameter = parameter.removeprefix("residual.").split(".", 1)
        return f"{side}.mid_block.resnets.{int(index) // 2}.{VAE_RESIDUAL[number]}.{parameter}"
    if section == "downsamples":
        block, layer, parameter = tail.split(".", 2)
        prefix = f"encoder.down_blocks.{block}"
        if layer == "residual":
            number, parameter = parameter.split(".", 1)
            return f"{prefix}.{VAE_RESIDUAL[number]}.{parameter}"
        if layer == "shortcut":
            return f"{prefix}.conv_shortcut.{parameter}"
        return f"{prefix}.{layer}.{parameter}"

    index, layer, parameter = tail.split(".", 2)
    block, slot = divmod(int(index), 4)
    prefix = f"decoder.up_blocks.{block}"
    if layer == "residual":
        number, parameter = parameter.split(".", 1)
        return f"{prefix}.resnets.{slot}.{VAE_RESIDUAL[number]}.{parameter}"
    if layer == "shortcut":
        return f"{prefix}.resnets.{slot}.conv_shortcut.{parameter}"
    return f"{prefix}.upsamplers.0.{layer}.{parameter}"


def expert_tensor(key, tensor, shape):
    if key == "patch_embedding_proj.weight":
        return tensor.reshape(shape)
    return tensor


def vae_tensor(key, tensor, shape):
    if key.endswith(".weight") and tensor.ndim >= 4:
        return tensor.movedim(-1, 1).contiguous()
    return tensor


def decode_affine_int4(packed, scales, biases, group_size):
    rows, words = packed.shape
    shifts = 4 * torch.arange(8, dtype=torch.int64)
    output = torch.empty((rows, words * 8), dtype=torch.bfloat16)
    # Limit the temporary FP32 and unpacked integer tensors to 128 rows.
    for start in range(0, rows, 128):
        stop = min(start + 128, rows)
        words_chunk = packed[start:stop].to(torch.int64)
        values = (words_chunk.unsqueeze(-1) >> shifts) & 15
        groups = values.reshape(stop - start, -1, group_size).float()
        scaled = groups * scales[start:stop, :, None].float()
        decoded = scaled + biases[start:stop, :, None].float()
        output[start:stop] = decoded.flatten(1)
    return output


def convert(
    source, target, state, rename, *, layout=None, split=False, affine_group_size=None
):
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        if affine_group_size:
            keys = [
                key
                for key in keys
                if key != "freqs" and not key.endswith((".scales", ".biases"))
            ]
        mapping = {key: rename(key) for key in keys}
        if (
            len(set(mapping.values())) != len(mapping)
            or set(mapping.values()) != state.keys()
        ):
            raise ValueError(f"Unexpected checkpoint keys in {source.name}")
        keys = list(mapping)
        midpoint = len(keys) // 2
        shards = (keys[:midpoint], keys[midpoint:]) if split else (keys,)
        weight_map = {}
        payload_bytes = 0
        for index, shard in enumerate(shards, 1):
            filename = (
                f"model-{index:05d}-of-{len(shards):05d}.safetensors"
                if split
                else target.name
            )
            weights = {}
            for key in shard:
                name = mapping[key]
                shape = state[name].shape
                tensor = checkpoint.get_tensor(key)
                if affine_group_size and tensor.dtype == torch.uint32:
                    prefix = key.removesuffix(".weight")
                    tensor = decode_affine_int4(
                        tensor,
                        checkpoint.get_tensor(f"{prefix}.scales"),
                        checkpoint.get_tensor(f"{prefix}.biases"),
                        affine_group_size,
                    )
                if layout:
                    tensor = layout(key, tensor, shape)
                if tensor.shape != shape:
                    raise ValueError(
                        f"{key} maps to {name} with shape {tensor.shape}, expected {shape}"
                    )
                weights[name] = tensor
                weight_map[name] = filename
                payload_bytes += tensor.nbytes
            save_file(weights, target.parent / filename, metadata={"format": "pt"})
    if split:
        index = {"metadata": {"total_size": payload_bytes}, "weight_map": weight_map}
        target.write_text(json.dumps(index, indent=2) + "\n")


def convert_bundle(source, metadata, output, *, expert_group_size=None):
    base = output / "wan22_base"
    with torch.device("meta"):
        expert = WanTransformer3DModel.from_config(
            WanTransformer3DModel.load_config(metadata / "transformer")
        ).state_dict()
        vae = AutoencoderKLWan.from_config(
            AutoencoderKLWan.load_config(metadata / "vae")
        ).state_dict()
        encoder_config = UMT5Config.from_pretrained(metadata / "text_encoder")
        encoder = UMT5EncoderModel(encoder_config).state_dict()
    # The encoder embedding shares the parameter stored under shared.weight.
    del encoder["encoder.embed_tokens.weight"]
    for expert_name in ("high_noise", "low_noise"):
        directory = output / expert_name
        directory.mkdir()
        convert(
            source / f"{expert_name}_model.safetensors",
            directory / "model.safetensors.index.json",
            expert,
            expert_key,
            layout=expert_tensor,
            split=True,
            affine_group_size=expert_group_size,
        )
    convert(
        source / "t5_encoder.safetensors",
        base / "text_encoder/model.safetensors",
        encoder,
        t5_key,
    )
    convert(
        source / "vae.safetensors",
        base / "vae/diffusion_pytorch_model.safetensors",
        vae,
        vae_key,
        layout=vae_tensor,
    )
