"""Convert the pinned BF16 DMD-merged MLX checkpoint to the CUDA layout."""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

SOURCE = "mlx-community/LongCat-Video-Avatar-1.5-bf16-dmd-merged"
REVISION = "e80d3712658fc91e2f2a0a8a3b5d7a6230ca9ab3"
SUPPORT = "meituan-longcat/LongCat-Video-Avatar-1.5"
SUPPORT_REVISION = "92016c71d5d318d0f5d84e4db30015a571484ab6"
AVATAR = "LongCat-Video-Avatar-1.5"
T5_INDEX = "model.safetensors.index.json"
DIFFUSION = "diffusion_pytorch_model.safetensors"
DIFFUSION_INDEX = f"{DIFFUSION}.index.json"
SUPPORT_FILES = (
    "whisper-large-v3/preprocessor_config.json",
    "vocal_separator/Kim_Vocal_2.onnx",
)
REGISTRY = "https://raw.githubusercontent.com/TRvlvr/application_data/3826b05b570dbd4fbedbc807758803b35348ba1b"
REGISTRY_FILES = {
    "download_checks.json": "filelists/download_checks.json",
    "mdx_model_data.json": "mdx_model_data/model_data_new.json",
    "vr_model_data.json": "vr_model_data/model_data_new.json",
}


T5_LAYERS = {
    "pos_embedding.embedding": "0.SelfAttention.relative_attention_bias",
    "attn": "0.SelfAttention",
    "norm1": "0.layer_norm",
    "ffn.gate_proj": "1.DenseReluDense.wi_0",
    "ffn.fc1": "1.DenseReluDense.wi_1",
    "ffn.fc2": "1.DenseReluDense.wo",
    "norm2": "1.layer_norm",
}


def t5_key(key):
    if key == "token_embedding.weight":
        return "shared.weight"
    if key == "norm.weight":
        return "encoder.final_layer_norm.weight"
    _, block, tail = key.split(".", 2)
    for layer, cuda_name in T5_LAYERS.items():
        if tail.startswith(f"{layer}."):
            return f"encoder.block.{block}.layer.{cuda_name}.{tail[len(layer) + 1 :]}"
    raise ValueError(f"Unmapped T5 key: {key}")


def inverse_layout(key, tensor, component):
    if component == "vae" and "gamma" in key:
        return tensor
    if tensor.ndim == 3:
        return tensor.transpose(1, 2).contiguous()
    if tensor.ndim >= 4 and component != "whisper":
        return tensor.permute(
            0, tensor.ndim - 1, *range(1, tensor.ndim - 1)
        ).contiguous()
    return tensor


def convert_t5(source, output):
    output.mkdir(parents=True)
    index = json.loads((source / T5_INDEX).read_text())
    converted_index = {}
    total_size = 0
    for shard in sorted(set(index["weight_map"].values())):
        state = {
            t5_key(key): tensor for key, tensor in load_file(source / shard).items()
        }
        save_file(state, output / shard, metadata={"format": "pt"})
        converted_index.update(dict.fromkeys(state, shard))
        total_size += sum(t.numel() * t.element_size() for t in state.values())
    result = {"metadata": {"total_size": total_size}, "weight_map": converted_index}
    (output / T5_INDEX).write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    copyfile(source / "config.json", output / "config.json")


def convert_diffusion(source, output, component):
    output.mkdir(parents=True)
    if component == "dit":
        index = json.loads((source / DIFFUSION_INDEX).read_text())
        shards = sorted(set(index["weight_map"].values()))
        copyfile(source / DIFFUSION_INDEX, output / DIFFUSION_INDEX)
    else:
        shards = ["model.safetensors" if component == "whisper" else DIFFUSION]
    for shard in shards:
        state = load_file(source / shard)
        target = output / (DIFFUSION if component == "whisper" else shard)
        if component == "dit" and all(t.ndim <= 2 for t in state.values()):
            target.symlink_to(source / shard)
        else:
            mapped = {
                key: inverse_layout(key, tensor, component)
                for key, tensor in state.items()
            }
            save_file(mapped, target, metadata={"format": "pt"})
    copyfile(source / "config.json", output / "config.json")


def assemble(source, support, root):
    avatar = root / AVATAR
    base = root / "LongCat-Video"
    convert_t5(source / "text_encoder", base / "text_encoder")
    convert_diffusion(source / "vae", base / "vae", "vae")
    convert_diffusion(source / "dit", avatar / "base_model", "dit")
    convert_diffusion(source / "audio_encoder", avatar / "whisper-large-v3", "whisper")
    (base / "tokenizer").symlink_to(source / "tokenizer", target_is_directory=True)
    (avatar / "scheduler").symlink_to(source / "scheduler", target_is_directory=True)
    for name in SUPPORT_FILES:
        path = avatar / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(support / name)
    for name, member in REGISTRY_FILES.items():
        urlretrieve(f"{REGISTRY}/{member}", avatar / "vocal_separator" / name)


def weights(cache):
    cache.mkdir(parents=True, exist_ok=True)
    converted = cache / REVISION
    if converted.is_dir():
        return converted / AVATAR
    source = Path(snapshot_download(SOURCE, revision=REVISION))
    support = Path(
        snapshot_download(
            SUPPORT, revision=SUPPORT_REVISION, allow_patterns=SUPPORT_FILES
        )
    )
    with TemporaryDirectory(prefix="convert-", dir=cache) as directory:
        staging = Path(directory) / "weights"
        assemble(source, support, staging)
        try:
            staging.rename(converted)
        except OSError:
            if not converted.is_dir():
                raise
    return converted / AVATAR
