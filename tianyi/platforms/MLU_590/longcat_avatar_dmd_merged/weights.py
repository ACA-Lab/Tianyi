"""Convert the DMD-merged LongCat Avatar MLX checkpoint to PyTorch layouts."""

import hashlib
import json
import shutil
from collections import defaultdict
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from torch.hub import get_dir

T5_LAYERS = {
    "pos_embedding.embedding": "layer.0.SelfAttention.relative_attention_bias",
    "attn": "layer.0.SelfAttention",
    "norm1": "layer.0.layer_norm",
    "ffn.gate_proj": "layer.1.DenseReluDense.wi_0",
    "ffn.fc1": "layer.1.DenseReluDense.wi_1",
    "ffn.fc2": "layer.1.DenseReluDense.wo",
    "norm2": "layer.1.layer_norm",
}


def t5_key(name):
    if name == "token_embedding.weight":
        return "shared.weight"
    if name == "norm.weight":
        return "encoder.final_layer_norm.weight"
    scope, block, path = name.split(".", 2)
    if scope == "blocks" and block.isdecimal():
        for layer, target in T5_LAYERS.items():
            prefix = layer + "."
            if path.startswith(prefix):
                param = path.removeprefix(prefix)
                return f"encoder.block.{block}.{target}.{param}"
    raise ValueError(f"Unexpected MLX text encoder tensor {name}")


def torch_layout(component, name, tensor):
    if component == "text_encoder":
        return tensor
    if component == "vae" and "gamma" in name:
        return tensor
    if tensor.ndim == 3 or (component in ("vae", "dit") and tensor.ndim in (4, 5)):
        # MLX stores convolution weights with input channels in the last axis.
        return tensor.movedim(-1, 1).contiguous()
    return tensor


def convert(source, target, component, source_name, index_file=None, target_name=None):
    target.mkdir(parents=True)
    shutil.copyfile(source / "config.json", target / "config.json")
    inventory = defaultdict(set)
    if index_file is not None:
        index = json.loads((source / index_file).read_text())
        for key, shard in index["weight_map"].items():
            inventory[shard].add(key)
    else:
        inventory[source_name] = None

    total_size = 0
    index = {}
    for shard, expected in sorted(inventory.items()):
        tensors = load_file(source / shard)
        if expected is not None and tensors.keys() != expected:
            raise ValueError(f"Safetensors index differs from shard {shard}")
        name = target_name or shard
        converted = {}
        for key, tensor in tensors.items():
            mapped = t5_key(key) if component == "text_encoder" else key
            if mapped in index:
                raise ValueError(f"Duplicate LongCat tensor {mapped}")
            converted[mapped] = torch_layout(component, key, tensor)
            total_size += tensor.numel() * tensor.element_size()
            index[mapped] = name
        save_file(converted, target / name, metadata={"format": "pt"})
    if index_file is not None:
        metadata = {"metadata": {"total_size": total_size}, "weight_map": index}
        (target / index_file).write_text(json.dumps(metadata, indent=2) + "\n")


def verify_files(root, hashes):
    for path, expected in hashes.items():
        with (root / path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected LongCat checkpoint file {path}")


def prepare_weights():
    config = json.loads(Path(__file__).with_name("checkpoint.json").read_text())
    cache = Path(get_dir()) / "longcat-avatar" / config["source"]["revision"]
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / "pytorch"
    with (cache / "conversion.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if destination.is_dir():
            return destination

        source = Path(snapshot_download(**config["source"], allow_patterns=["*/*"]))
        verify_files(source, config["sha256"])

        support = Path(
            snapshot_download(
                **config["support"],
                allow_patterns=[
                    "whisper-large-v3/preprocessor_config.json",
                    "vocal_separator/*",
                ],
            )
        )
        verify_files(support, config["support_sha256"])
        with TemporaryDirectory(dir=cache, prefix="convert-") as scratch:
            root = Path(scratch) / "weights"
            base = root / "LongCat-Video"
            avatar = root / "LongCat-Video-Avatar-1.5"
            convert(
                source / "text_encoder",
                base / "text_encoder",
                "text_encoder",
                None,
                "model.safetensors.index.json",
            )
            (base / "tokenizer").symlink_to(
                source / "tokenizer", target_is_directory=True
            )
            convert(
                source / "vae",
                base / "vae",
                "vae",
                "diffusion_pytorch_model.safetensors",
            )
            convert(
                source / "dit",
                avatar / "base_model",
                "dit",
                None,
                "diffusion_pytorch_model.safetensors.index.json",
            )
            (avatar / "scheduler").symlink_to(
                source / "scheduler", target_is_directory=True
            )
            whisper = avatar / "whisper-large-v3"
            convert(
                source / "audio_encoder",
                whisper,
                "audio_encoder",
                "model.safetensors",
                target_name="diffusion_pytorch_model.safetensors",
            )
            shutil.copyfile(
                support / "whisper-large-v3/preprocessor_config.json",
                whisper / "preprocessor_config.json",
            )
            (avatar / "vocal_separator").symlink_to(
                support / "vocal_separator", target_is_directory=True
            )
            root.rename(destination)
    return destination
