"""Decompose a photograph into two RGBA layers with Qwen-Image-Layered Q6_K."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from diffusers import QwenImageLayeredPipeline, QwenImageTransformer2DModel
from gguf import GGUFReader
from gguf.quants import dequantize
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import save_file

from tianyi.models.qwen_image_layering import decompose

CONFIG = Path(__file__).with_name("config.json")
INDEX = "diffusion_pytorch_model.safetensors.index.json"


def convert_transformer(checkpoint, base, output):
    weight_map = json.loads((base / INDEX).read_text())["weight_map"]
    reader = GGUFReader(str(checkpoint))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    if len(tensors) != len(reader.tensors) or tensors.keys() != weight_map.keys():
        raise ValueError("GGUF tensor names differ from the native transformer index")

    shards = {}
    for name, shard in weight_map.items():
        shards.setdefault(shard, []).append(name)

    for shard, names in shards.items():
        state = {}
        for name in names:
            tensor = tensors[name]
            value = dequantize(tensor.data, tensor.tensor_type)
            if value.shape != tuple(reversed(tensor.shape)):
                raise ValueError(
                    f"Incorrect dequantized shape for {name}: {value.shape}"
                )
            state[name] = torch.from_numpy(np.ascontiguousarray(value)).to(
                torch.bfloat16
            )
        save_file(state, output / shard, metadata={"format": "pt"})
        del state

    shutil.copyfile(base / "config.json", output / "config.json")
    shutil.copyfile(base / INDEX, output / INDEX)


def load_pipeline():
    config = json.loads(CONFIG.read_text())
    checkpoint = Path(hf_hub_download(**config["checkpoint"]))
    base = Path(snapshot_download(**config["base"]))
    with TemporaryDirectory(
        prefix="qwen-layered-bf16-", dir=checkpoint.parent
    ) as cache:
        convert_transformer(checkpoint, base / "transformer", Path(cache))
        transformer = QwenImageTransformer2DModel.from_pretrained(
            cache, torch_dtype=torch.bfloat16, local_files_only=True
        )
        pipeline = QwenImageLayeredPipeline.from_pretrained(
            base,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        pipeline.enable_sequential_cpu_offload()
    return pipeline, config["sampling"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pipeline, sampling = load_pipeline()
    with Image.open(args.image) as original:
        decompose(pipeline, sampling, original, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
