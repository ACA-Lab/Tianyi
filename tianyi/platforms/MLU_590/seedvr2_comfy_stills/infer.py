"""Restore still images with SeedVR2 7B on MLU590."""

import argparse
import runpy
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import torch_mlu  # noqa: F401
from src.optimization.mlu_device import install_memory_backend

from tianyi.models.seedvr2_comfy.infer import download_weights

ROOT = Path("/opt/tianyi/seedvr2-comfy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    weights, dit = download_weights()
    # SDPA needs no NVIDIA Transformer Engine bindings.
    transformer_engine = ModuleType("transformer_engine")
    transformer_engine.__spec__ = ModuleSpec("transformer_engine", loader=None)
    sys.modules["transformer_engine"] = transformer_engine
    install_memory_backend()
    entry = ROOT / "inference_cli.py"
    sys.argv = [
        str(entry),
        str(args.input),
        "--model_dir",
        weights,
        "--dit_model",
        dit,
        "--output",
        str(args.output_dir),
        "--output_format",
        "png",
        "--resolution",
        "720",
        "--max_resolution",
        "1280",
        "--batch_size",
        "1",
        "--attention_mode",
        "sdpa",
        "--seed",
        str(args.seed),
        "--cache_dit",
        "--cache_vae",
        "--dit_offload_device",
        "cpu",
        "--vae_offload_device",
        "cpu",
        "--tensor_offload_device",
        "cpu",
    ]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
