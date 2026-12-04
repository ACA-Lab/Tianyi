"""Animate portraits with the four-GPU Live-Avatar pipeline."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path("/opt/tianyi/live-avatar")


def generate(requests, output, seed):
    from huggingface_hub import hf_hub_download, snapshot_download

    base = snapshot_download(
        "Wan-AI/Wan2.2-S2V-14B",
        revision="dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b",
        allow_patterns=[
            "config.json",
            "diffusion_pytorch_model*",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "google/umt5-xxl/*",
            "wav2vec2-large-xlsr-53-english/config.json",
            "wav2vec2-large-xlsr-53-english/model.safetensors",
        ],
    )
    lora = hf_hub_download(
        "Quark-Vision/Live-Avatar",
        "liveavatar.safetensors",
        revision="92cdccd12a91e8a63767a7c821b7c75e51d5a172",
    )
    for request in requests.values():
        request["image"] = str(Path(request["image"]).resolve())
        request["audio"] = str(Path(request["audio"]).resolve())
    first = next(iter(requests.values()))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".live-avatar-", dir=output) as directory:
        work = Path(directory)
        manifest = work / "requests.json"
        manifest.write_text(json.dumps(requests, ensure_ascii=False))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=4",
                str(SOURCE / "minimal_inference/batch_eval.py"),
                "--sample_list",
                str(manifest),
                "--task",
                "s2v-14B",
                "--size",
                "720*400",
                "--base_seed",
                str(seed),
                "--image",
                first["image"],
                "--audio",
                first["audio"],
                "--ckpt_dir",
                base,
                "--training_config",
                str(SOURCE / "liveavatar/configs/s2v_causal_sft.yaml"),
                "--offload_model",
                "True",
                "--convert_model_dtype",
                "--dit_fsdp",
                "--num_gpus_dit",
                "4",
                "--offload_kv_cache",
                "--infer_frames",
                "48",
                "--t5_fsdp",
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
        for position, name in enumerate(requests, start=1):
            (video,) = work.glob(f"sample_{position:04d}_*.mp4")
            shutil.move(video, output / f"{name}.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests",
        type=Path,
        required=True,
        help="JSON mapping IDs to prompt, image, audio and num_clip",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed of the first request"
    )
    args = parser.parse_args()
    generate(
        json.loads(args.requests.read_text()), args.output_dir.resolve(), args.seed
    )


if __name__ == "__main__":
    main()
