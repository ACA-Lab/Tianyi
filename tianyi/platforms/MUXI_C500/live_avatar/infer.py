"""Animate portraits with Live-Avatar on one MetaX C500."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.live_avatar.infer import SOURCE


def generate(requests, output, seed):
    base = snapshot_download(
        "Wan-AI/Wan2.2-S2V-14B",
        revision="dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b",
        allow_patterns=[
            "config.json",
            "diffusion_pytorch_model*",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "google/umt5-xxl/*",
            "wav2vec2-large-xlsr-53-english/*.json",
            "wav2vec2-large-xlsr-53-english/model.safetensors",
        ],
    )
    lora = hf_hub_download(
        "Quark-Vision/Live-Avatar",
        "liveavatar.safetensors",
        revision="92cdccd12a91e8a63767a7c821b7c75e51d5a172",
    )
    output.mkdir(parents=True, exist_ok=True)
    # Each portrait starts with an empty streaming VAE cache.
    for index, (name, request) in enumerate(requests.items()):
        for key in ("image", "audio"):
            request[key] = str(Path(request[key]).resolve())
        with TemporaryDirectory(dir=output) as directory:
            work = Path(directory)
            manifest = work / "requests.json"
            manifest.write_text(json.dumps({name: request}, ensure_ascii=False))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=1",
                    SOURCE / "minimal_inference/batch_eval.py",
                    "--sample_list",
                    manifest,
                    "--task",
                    "s2v-14B",
                    "--size",
                    "720*400",
                    "--base_seed",
                    str(seed + index),
                    "--image",
                    request["image"],
                    "--audio",
                    request["audio"],
                    "--ckpt_dir",
                    base,
                    "--training_config",
                    SOURCE / "liveavatar/configs/s2v_causal_sft.yaml",
                    "--offload_model",
                    "True",
                    "--convert_model_dtype",
                    "--num_gpus_dit",
                    "1",
                    "--offload_kv_cache",
                    "--infer_frames",
                    "48",
                    "--load_lora",
                    "--lora_path_dmd",
                    lora,
                    "--sample_steps",
                    "4",
                    "--sample_guide_scale",
                    "0",
                    "--sample_solver",
                    "euler",
                    "--save_dir",
                    f"{work}/",
                ],
                cwd=work,
                check=True,
            )
            (video,) = work.glob("sample_0001_*.mp4")
            shutil.move(video, output / f"{name}.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.environ.update(
        ENABLE_COMPILE="false",
        DISABLE_PYTORCH_USE_FLASHATTN="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        NCCL_CUMEM_ENABLE="0",
        NUMBA_CACHE_DIR="/tmp/numba",
        TOKENIZERS_PARALLELISM="false",
        MKL_NUM_THREADS="8",
    )
    generate(
        json.loads(args.requests.read_text()), args.output_dir.resolve(), args.seed
    )


if __name__ == "__main__":
    main()
