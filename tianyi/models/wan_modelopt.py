"""Load a Wan ModelOpt release using its BF16 weight reconstruction for A100."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import WanPipeline, WanTransformer3DModel
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
from safetensors import safe_open
from safetensors.torch import save_file


def load_expert(source, unpack_shard):
    config = json.loads((source / "config.json").read_text())
    del config["quantization_config"]
    index_name = "diffusion_pytorch_model.safetensors.index.json"
    index = json.loads((source / index_name).read_text())
    with TemporaryDirectory(dir=HF_HUB_CACHE) as tmp:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps(config))
        weights = {}
        total_size = 0
        for shard in sorted(set(index["weight_map"].values())):
            with safe_open(source / shard, framework="pt", device="cpu") as reader:
                tensors = unpack_shard(reader)
            save_file(tensors, root / shard, metadata={"format": "pt"})
            weights.update(dict.fromkeys(tensors, shard))
            total_size += sum(t.nbytes for t in tensors.values())
            del tensors
        index = {"metadata": {"total_size": total_size}, "weight_map": weights}
        (root / index_name).write_text(json.dumps(index))
        return WanTransformer3DModel.from_pretrained(
            root, torch_dtype=torch.bfloat16, local_files_only=True
        )


def load_pipeline(config, *, unpack_shard):
    root = Path(snapshot_download(**config["checkpoint"]))
    experts = {
        name: load_expert(root / name, unpack_shard)
        for name in ("transformer", "transformer_2")
    }
    return WanPipeline.from_pretrained(
        root, **experts, torch_dtype=torch.bfloat16, local_files_only=True
    )
